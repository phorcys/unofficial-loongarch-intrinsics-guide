// v2 DRM submit backend for the LG200 compute carrier: see drm_v2.hpp for the
// selection contract and drm.cpp for the v1 path it sits beside.
//
// The ioctl order and the struct-filling conventions below are the ones the v2
// reference client uses (mesa-v2-lco src/loonggpu/common: loonggpu_ioctl.c,
// loonggpu_winsys.c, loonggpu_submit.c, and vkcore/loonggpu_vk_submit.c for the
// native compute queue), re-derived here rather than copied wholesale:
//
//   open(renderD128)                        - no libdrm device object exists
//   DEVICE_QUERY x N                        - same fields/caching as
//                                             loonggpu_drm_query()
//   VM_CREATE                               - va_gpu_base/va_size are the
//                                             address contract; must be 0
//   GEM_CREATE + GEM_MMAP per buffer        - GEM_CREATE never maps
//   VM_BIND (all ops, one request)          - the ONLY way a mapping exists;
//                                             'out' syncobj = PTEs written
//   QUEUE_CREATE(COMPUTE_NATIVE)            - CPIPE command streams
//   EXEC (one IB + timeline out point)      - carries no buffer list
//   syncobj wait                            - absolute CLOCK_MONOTONIC
//   QUEUE_DESTROY, VM_DESTROY, GEM_CLOSE, close
//
// Three properties of THIS kernel shape the stream this file builds, and each
// one is a rejection, not a warning (loonggpu-dkms-v2 gpu/loonggpu_exec.c):
//
//  1. loonggpu_mcs_launch_valid() only runs its strict path when the IB starts
//     with the vendor's STSCFG(4,3) word, and then the IB must be EXACTLY the
//     48-dword (192-byte) packed lg200_mcs_launch record: fixed state-command
//     ids 0x40/0x50/0x58/0x60/0x68, group_hi 0x10000, private_hi 0x20000, zero
//     private descriptor/backing/slot_size, group enable bits 0x700 (0x787),
//     rsrc1 == (waves << 27) | 0x3c2076, and a ZERO SBMT signal word.  That is
//     the byte layout loongvk_mcs_build_dispatch() emits for kd_flags 0x0fac
//     with a zero scratch descriptor, padded to 192 bytes with NOPs (0x00, so
//     the tail is zero as the kernel requires).
//  2. the descriptor it reads back from kd[0] must agree with the stream field
//     for field: flags 0x0fac, private_bytes 0, shared_bytes, rsrc0, rsrc1,
//     entry, kernarg, local[] and grid[] == groups[] * local[].
//  3. rsrc1's float-mode bits must be the vendor default (0x3C0000).  The v1
//     path deliberately asks for FLUSH_SOURCE_OUTPUT there; this kernel rejects
//     that word, so the v2 dispatch's denormal mode is the hardware default
//     and the two backends are NOT bit-identical in that one field.  None of
//     the integer probes this exists for reads it.

#include "drm_v2.hpp"

#include "carrier_map.hpp"
#include "ps_packet.hpp"
#include "loonggpu_uapi_v2.h"
#include "mcs/loongvk_mcs.h"
#include "mcs/mcs_kd.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(LGPU_V2_HAVE_DRM_UAPI)
#define LGPU_HAVE_DRM_V2 1

#include <ctime>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace lgpu::drm {

DrmApi selected_api() {
  static const DrmApi api = [] {
    const char* text = std::getenv("LGPU_DRM_API");
    if (text == nullptr) return DrmApi::Auto;
    if (std::strcmp(text, "v1") == 0) return DrmApi::V1;
    if (std::strcmp(text, "v2") == 0) return DrmApi::V2;
    if (std::strcmp(text, "auto") == 0) return DrmApi::Auto;
    std::fprintf(stderr,
                 "drm: LGPU_DRM_API=%s is not one of v1|v2|auto; using auto\n",
                 text);
    return DrmApi::Auto;
  }();
  return api;
}

const char* api_name(DrmApi api) {
  switch (api) {
    case DrmApi::V1: return "v1";
    case DrmApi::V2: return "v2";
    case DrmApi::Auto: break;
  }
  return "auto";
}

#if defined(LGPU_HAVE_DRM_V2)

namespace v2 {
namespace {

// The render nodes to try, in order.  v1 libdrm walks the DRM device list; this
// backend needs one node and the LG200 is the only DRM device on the platform,
// so an explicit short list is clearer than a dependency on libdrm's enumerator.
constexpr const char* kRenderNodes[] = {
    "/dev/dri/renderD128",
    "/dev/dri/renderD129",
    "/dev/dri/renderD130",
    "/dev/dri/renderD131",
};

// The trampoline stub the carriers reach with an indirect control transfer.  A
// copy of drm.cpp's kTrampolineWords: the same four dwords at the same VA
// (carrier::kCsTrampolineVa), because the programs carry that VA as a constant.
// `nop` then `exit`.
constexpr std::uint32_t kTrampolineWords[4] = {
    0x00000000u, 0x40300000u,
    0x00000000u, 0x402e0000u,
};

// The MCS stream's own VA.  v2 has no user ring, so compute_va_layout().ring_base
// - the place the v1 carrier puts its index block and ring - is free; EXEC names
// the IB directly and requires it to be page aligned, which a page start gives.
// The stream address therefore does not move between backends, and a program
// that (wrongly) names the ring VA still lands in a mapped page.
constexpr std::uint64_t kStreamVa = carrier::kCsRingBaseVa;

// Armed value of the carrier's completion word.  The v1 ABI decrements it to 0;
// see drm_v2.hpp for why the v2 device never writes it.
constexpr std::uint64_t kSignalArmed = 1;

constexpr std::uint32_t kKernargBytes = 0x2000;  // one page, as in drm.cpp
constexpr std::uint64_t kKdBytes = LOONGVK_KD_SIZE;

int ioctl_call(int fd, unsigned long request, void* arg) {
  int ret;
  do {
    ret = ::ioctl(fd, request, arg);
  } while (ret == -1 && errno == EINTR);
  return ret == -1 ? -errno : 0;
}

// The ioctl layer reports -errno, so the text has to name the errno without
// losing which call produced it.
std::string stage_error(const char* stage, int err) {
  char buf[384];
  std::snprintf(buf, sizeof buf, "%s: %s (%d)", stage,
                err ? std::strerror(err < 0 ? -err : err) : "ok", err);
  return buf;
}

std::uint64_t round_up(std::uint64_t value, std::uint64_t align) {
  return ((value + align - 1) / align) * align;
}

// drm_syncobj_wait's timeout is an ABSOLUTE CLOCK_MONOTONIC deadline; a relative
// value expires immediately (see loonggpu_ioctl.h's note on this and the
// measured ETIME it caused on LG200).  Same conversion as
// loonggpu_drm_timeout_to_abs(): 0 means poll.
std::int64_t deadline_ns(std::uint64_t timeout_ms) {
  if (timeout_ms == 0) return 0;
  struct timespec now = {};
  if (clock_gettime(CLOCK_MONOTONIC, &now) != 0) return 0;
  const std::uint64_t base = static_cast<std::uint64_t>(now.tv_sec) * 1000000000ull +
                             static_cast<std::uint64_t>(now.tv_nsec);
  const std::uint64_t want = timeout_ms * 1000000ull;
  if (base > 0x7fffffffffffffffull || want > 0x7fffffffffffffffull - base)
    return 0x7fffffffffffffffull;
  return static_cast<std::int64_t>(base + want);
}

int query_one(int fd, std::uint64_t param, std::uint64_t* value) {
  struct lgpu_v2_device_query args = {};
  args.param = param;
  const int ret = ioctl_call(fd, DRM_IOCTL_LGPU_V2_DEVICE_QUERY, &args);
  if (ret != 0) return ret;
  *value = args.value;
  return 0;
}

int gem_create(int fd, std::uint64_t bytes, std::uint32_t* handle) {
  struct lgpu_v2_gem_create args = {};
  args.size = bytes;
  // No DEVICE_LOCAL: every buffer here is written and read by the CPU through
  // GEM_MMAP, and the system-memory placement is what the reference chooses for
  // client buffers (LOONG_BO_DOMAIN_GTT).  It is also the placement that cannot
  // fail on a VM whose addressing contract excludes VRAM.
  args.flags = 0;
  const int ret = ioctl_call(fd, DRM_IOCTL_LGPU_V2_GEM_CREATE, &args);
  if (ret != 0) return ret;
  *handle = args.handle;
  return 0;
}

int gem_mmap(int fd, std::uint32_t handle, std::uint64_t bytes, void** map) {
  struct lgpu_v2_gem_mmap args = {};
  args.handle = handle;
  const int ret = ioctl_call(fd, DRM_IOCTL_LGPU_V2_GEM_MMAP, &args);
  if (ret != 0) return ret;
  void* ptr = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd,
                     static_cast<off_t>(args.offset));
  if (ptr == MAP_FAILED) return -errno;
  *map = ptr;
  return 0;
}

int gem_close(int fd, std::uint32_t handle) {
  struct drm_gem_close args = {};
  args.handle = handle;
  return ioctl_call(fd, DRM_IOCTL_GEM_CLOSE, &args);
}

int syncobj_create(int fd, std::uint32_t* handle) {
  struct drm_syncobj_create args = {};
  const int ret = ioctl_call(fd, DRM_IOCTL_SYNCOBJ_CREATE, &args);
  if (ret != 0) return ret;
  *handle = args.handle;
  return 0;
}

int syncobj_destroy(int fd, std::uint32_t handle) {
  struct drm_syncobj_destroy args = {};
  args.handle = handle;
  return ioctl_call(fd, DRM_IOCTL_SYNCOBJ_DESTROY, &args);
}

// Binary wait (no point): the VM_BIND completion object and the legacy EXEC
// output form.
int syncobj_wait_binary(int fd, std::uint32_t handle, std::int64_t deadline) {
  std::uint32_t handles[1] = {handle};
  struct drm_syncobj_wait args = {};
  args.handles = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(handles));
  args.timeout_nsec = deadline;
  args.count_handles = 1;
  args.flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL;
  return ioctl_call(fd, DRM_IOCTL_SYNCOBJ_WAIT, &args);
}

int syncobj_wait_timeline(int fd, std::uint32_t handle, std::uint64_t point,
                          std::int64_t deadline) {
  std::uint32_t handles[1] = {handle};
  std::uint64_t points[1] = {point};
  struct drm_syncobj_timeline_wait args = {};
  args.handles = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(handles));
  args.points = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(points));
  args.timeout_nsec = deadline;
  args.count_handles = 1;
  args.flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL;
  return ioctl_call(fd, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &args);
}

// One GEM object and the VA it is bound at.
struct Buffer {
  std::uint32_t handle = 0;
  std::uint64_t va = 0;
  std::uint64_t bytes = 0;
  std::uint32_t access = 0;
  std::uint8_t* map = nullptr;
};

// One DRM file's worth of state, torn down in the kernel's documented order.
// The destructor is the only teardown path, so an early return cannot leak a
// VM slot (the v2 UAPI charges VM admission against a device-wide pool, and a
// retained slot is what makes the next VM_CREATE fail with ENOSPC).
struct Session {
  int fd = -1;
  std::uint64_t features = 0;
  std::uint32_t page = 0;
  std::uint32_t vm_id = 0;
  std::uint32_t queue_id = 0;
  bool vm_live = false;
  bool queue_live = false;
  std::vector<Buffer> buffers;
  std::vector<std::uint32_t> syncobjs;

  Session() = default;
  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;
  ~Session() { teardown(); }

  void teardown() {
    if (fd >= 0 && queue_live) {
      // The queue first: a VM destroyed under a live queue is the shape the
      // reference client refuses to produce.
      struct lgpu_v2_queue_destroy args = {};
      args.queue_id = queue_id;
      (void)ioctl_call(fd, DRM_IOCTL_LGPU_V2_QUEUE_DESTROY, &args);
      queue_live = false;
    }
    if (fd >= 0 && vm_live) {
      struct lgpu_v2_vm_destroy args = {};
      args.vm_id = vm_id;
      (void)ioctl_call(fd, DRM_IOCTL_LGPU_V2_VM_DESTROY, &args);
      vm_live = false;
    }
    for (auto it = syncobjs.rbegin(); it != syncobjs.rend(); ++it) {
      if (fd >= 0) (void)syncobj_destroy(fd, *it);
    }
    syncobjs.clear();
    for (auto& buffer : buffers) {
      if (buffer.map != nullptr) {
        ::munmap(buffer.map, buffer.bytes);
        buffer.map = nullptr;
      }
      if (fd >= 0 && buffer.handle != 0) (void)gem_close(fd, buffer.handle);
    }
    buffers.clear();
    if (fd >= 0) {
      ::close(fd);
      fd = -1;
    }
  }
};

// The v2 flavour of drm.cpp's make_cs_dispatch().  The differences are the
// three the kernel's validator forces (zero SBMT signal, default float mode,
// zero scratch descriptor) plus the fixed apertures it pins.
void make_dispatch(loongvk_mcs_dispatch& d, const ComputeSubmitRequest& request) {
  d = loongvk_mcs_dispatch{};
  d.kd_flags = LOONGVK_KD_FLAGS;
  d.kernel_object = carrier::kCsKdVa;
  d.entry = carrier::kCsTextVa;
  d.kernarg_address = carrier::kCsKernargVa;
  // The kernel builds its own dispatch signal in the VM's MQ page and rejects a
  // non-zero signal word here, so this is not 'no signal' - it is 'the kernel
  // supplies it'.
  d.completion_signal = 0;
  d.num_sgprs = request.num_sgprs;
  d.num_vgprs = request.num_vgprs;
  d.shared_segment_size = request.shared_segment_size;
  for (int i = 0; i < 3; ++i) {
    d.group_size[i] = static_cast<std::uint16_t>(request.group[i]);
    d.grid_size[i] = request.grid[i];
  }
  d.group_aperture_hi = 0x00010000u;    // kernel: 0x10000 exactly
  d.private_aperture_hi = 0x00020000u;  // kernel: 0x20000 exactly
  // A dispatch with no scratch region declares a zero private descriptor and
  // zero backing; the v1 path's 0x00ca4fac/0x80000000 word is a vendor default
  // the v2 validator does not accept.
  for (int i = 0; i < 4; ++i) d.scratch_resource_descriptor[i] = 0;
  d.scratch_backing_lo = 0;
  d.scratch_backing_hi = 0;
  d.private_segment_size = 0;
  d.has_scratch = false;
  d.scratch_slot_size_log2 = 0;
  // LOONGVK_KD_FLOAT_MODE_UNSET means 'hardware default' to the builder, which
  // packs the vendor word 0x3C0000 into rsrc1 - the only value rsrc1 may carry.
  d.float_mode = LOONGVK_KD_FLOAT_MODE_UNSET;
}

// Builds the 96-byte descriptor and the 192-byte stream for one launch.  Kept
// together so the stream and the descriptor it names cannot disagree.
bool plan_bytes(const ComputeSubmitRequest& request, std::vector<std::uint8_t>& kd,
                std::vector<std::uint8_t>& stream, std::string& error) {
  loongvk_mcs_dispatch d;
  make_dispatch(d, request);
  kd.assign(LOONGVK_KD_SIZE, 0u);
  if (!loongvk_mcs_patch_kd(kd.data(), kd.size(), &d)) {
    error = "loongvk_mcs_patch_kd failed (zero group dimension or short buffer)";
    return false;
  }
  // patch_kd writes only per-dispatch fields; the flag word is the descriptor's
  // creation-time word, which this backend has to supply (see drm.cpp).
  const std::uint32_t flags = LOONGVK_KD_FLAGS;
  std::memcpy(kd.data(), &flags, sizeof flags);
  std::vector<std::uint8_t> out(LOONGVK_MCS_MAX_LEN);
  std::size_t len = 0;
  if (!loongvk_mcs_build_dispatch(out.data(), out.size(), &d, &len)) {
    error = "loongvk_mcs_build_dispatch failed";
    return false;
  }
  stream.assign(out.begin(), out.begin() + static_cast<std::ptrdiff_t>(len));
  return true;
}

}  // namespace

// Which queue the compute stream goes through.  FEATURE_COMPUTE_QUEUE
// describes the native CPIPE queue only; a v2 kernel whose compute runs on the
// command ring advertises it clear and still accepts QUEUE_CREATE(COMPUTE),
// so the choice is an override rather than a guess made from the feature word.
enum class QueueChoice { Native, Compute, Gfx };

QueueChoice queue_choice() {
  const char* text = std::getenv("LGPU_V2_QUEUE");
  if (text == nullptr || std::strcmp(text, "native") == 0) {
    return QueueChoice::Native;
  }
  if (std::strcmp(text, "compute") == 0) return QueueChoice::Compute;
  if (std::strcmp(text, "gfx") == 0) return QueueChoice::Gfx;
  std::fprintf(stderr, "drm: LGPU_V2_QUEUE=%s not native|compute|gfx; using native\n", text);
  return QueueChoice::Native;
}

std::uint32_t queue_type(QueueChoice choice) {
  switch (choice) {
    case QueueChoice::Compute:
      return LGPU_V2_QUEUE_COMPUTE;
    case QueueChoice::Gfx:
      return LGPU_V2_QUEUE_GFX;
    case QueueChoice::Native:
      break;
  }
  return LGPU_V2_QUEUE_COMPUTE_NATIVE;
}

bool available(std::string& why) {
  struct Cached {
    bool ok = false;
    std::string why;
  };
  static const Cached cached = [] {
    Cached result;
    Session session;
    for (const char* node : kRenderNodes) {
      session.fd = ::open(node, O_RDWR | O_CLOEXEC);
      if (session.fd >= 0) break;
    }
    if (session.fd < 0) {
      result.why = stage_error("open render node", -errno);
      return result;
    }
    std::uint64_t family = 0;
    int ret = query_one(session.fd, LGPU_V2_PARAM_FAMILY, &family);
    if (ret != 0) {
      result.why = stage_error("DEVICE_QUERY(FAMILY) [v1 kernel?]", ret);
      return result;
    }
    std::uint64_t features = 0;
    ret = query_one(session.fd, LGPU_V2_PARAM_FEATURES, &features);
    if (ret != 0) {
      result.why = stage_error("DEVICE_QUERY(FEATURES)", ret);
      return result;
    }
    if ((features & LGPU_V2_FEATURE_VM_BIND) == 0) {
      result.why = "DEVICE_QUERY(FEATURES) does not advertise VM_BIND";
      return result;
    }
    // LGPU_V2_FORCE=1 asks the kernel for the native queue even when the
    // feature word does not advertise it: whether the ioctl refuses is a fact
    // about the loaded module, and the feature word is only its claim.
    const bool forced = std::getenv("LGPU_V2_FORCE") != nullptr;
    if (!forced && (features & LGPU_V2_FEATURE_COMPUTE_QUEUE) == 0 &&
        queue_choice() == QueueChoice::Native) {
      result.why =
          "DEVICE_QUERY(FEATURES) does not advertise COMPUTE_QUEUE; set "
          "LGPU_V2_QUEUE=compute to submit through the command ring";
      return result;
    }
    result.ok = true;
    return result;
  }();
  why = cached.why;
  return cached.ok;
}

ComputeSubmitReport submit_compute(const ComputeSubmitRequest& request) {
  ComputeSubmitReport report;
  report.status = ComputeSubmitReport::Status::Rejected;

  // ---- request validation, the same rules the v1 path applies -------------
  if (request.text.empty()) {
    report.detail = "empty kernel text";
    return report;
  }
  if (request.output_size == 0) {
    report.detail = "zero output size";
    return report;
  }
  for (int i = 0; i < 3; ++i) {
    if (request.group[i] == 0) {
      report.detail = "zero group dimension";
      return report;
    }
    if (request.group[i] > 0xffffu) {
      report.detail = "group dimension above the 16-bit launch field";
      return report;
    }
    // The kernel reads the descriptor back and requires grid == groups * local,
    // where groups is what the stream's group command carries (grid / group).
    // A grid that is not a multiple of the group would make the two disagree and
    // the EXEC is rejected outright, so it is refused with its own message here.
    if (request.grid[i] == 0 || request.grid[i] % request.group[i] != 0) {
      report.detail =
          "grid is not a positive multiple of the workgroup size (the v2 kernel "
          "descriptor requires grid == workgroup count * local size)";
      return report;
    }
  }

  Session session;
  for (const char* node : kRenderNodes) {
    session.fd = ::open(node, O_RDWR | O_CLOEXEC);
    if (session.fd >= 0) break;
  }
  if (session.fd < 0) {
    report.detail = stage_error("open render node", -errno);
    return report;
  }

  // ---- device facts --------------------------------------------------------
  {
    std::uint64_t family = 0;
    std::uint64_t va_bits = 0;
    std::uint64_t page = 0;
    int ret = query_one(session.fd, LGPU_V2_PARAM_FAMILY, &family);
    if (ret != 0) {
      report.detail = stage_error("DEVICE_QUERY(FAMILY)", ret);
      return report;
    }
    ret = query_one(session.fd, LGPU_V2_PARAM_VA_BITS, &va_bits);
    if (ret != 0) {
      report.detail = stage_error("DEVICE_QUERY(VA_BITS)", ret);
      return report;
    }
    ret = query_one(session.fd, LGPU_V2_PARAM_GPU_PAGE_SIZE, &page);
    if (ret != 0) {
      report.detail = stage_error("DEVICE_QUERY(GPU_PAGE_SIZE)", ret);
      return report;
    }
    ret = query_one(session.fd, LGPU_V2_PARAM_FEATURES, &session.features);
    if (ret != 0) {
      report.detail = stage_error("DEVICE_QUERY(FEATURES)", ret);
      return report;
    }
    if (page == 0 || (page & (page - 1)) != 0) {
      report.detail = "DEVICE_QUERY(GPU_PAGE_SIZE) is not a power of two";
      return report;
    }
    session.page = static_cast<std::uint32_t>(page);
    const bool forced = std::getenv("LGPU_V2_FORCE") != nullptr;
    if (!forced && (session.features & LGPU_V2_FEATURE_COMPUTE_QUEUE) == 0 &&
        queue_choice() == QueueChoice::Native) {
      report.detail =
          "the device does not advertise a native compute queue "
          "(FEATURE_COMPUTE_QUEUE); set LGPU_V2_QUEUE=compute instead";
      return report;
    }
  }

  // ---- the stream and the descriptor, on the host --------------------------
  std::vector<std::uint8_t> kd_bytes;
  std::vector<std::uint8_t> stream;
  {
    std::string error;
    if (!plan_bytes(request, kd_bytes, stream, error)) {
      report.detail = error;
      return report;
    }
  }
  // The kernel's native path accepts exactly one IB, and its length is the
  // packed launch record rounded up to 64 bytes.  Anything else is a stream it
  // never parses as a launch, so the mismatch is caught here rather than by the
  // ioctl returning EINVAL after the doorbell.
  const std::size_t want_stream = 48u * 4u;
  if (stream.size() != want_stream) {
    char buf[192];
    std::snprintf(buf, sizeof buf,
                  "the MCS stream is %zu bytes, but the v2 kernel accepts only "
                  "the 192-byte packed launch record",
                  stream.size());
    report.detail = buf;
    return report;
  }

  // ---- VM -----------------------------------------------------------------
  {
    struct lgpu_v2_vm_create args = {};
    // No LOW_VA: that narrows the VM to 4 GiB, and the carrier's window starts
    // at 0x100000000.
    const int ret = ioctl_call(session.fd, DRM_IOCTL_LGPU_V2_VM_CREATE, &args);
    if (ret != 0) {
      report.detail = stage_error("VM_CREATE", ret);
      return report;
    }
    session.vm_id = args.vm_id;
    session.vm_live = true;
    // The address contract: client VA v < va_size is GPU address va_gpu_base + v.
    // Every address this carrier names is an absolute GPU VA (the programs carry
    // them as literals), so a non-zero base would put every buffer somewhere the
    // program does not look - silently for the CPU side, as a fault on the GPU.
    if (args.va_gpu_base != 0) {
      char buf[320];
      std::snprintf(buf, sizeof buf,
                    "VM_CREATE returned the identity/GART addressing contract "
                    "(va_gpu_base=0x%llx, va_size=0x%llx): the carrier's fixed VAs "
                    "are GPU addresses, so binding them as client VAs would shift "
                    "every one of them",
                    static_cast<unsigned long long>(args.va_gpu_base),
                    static_cast<unsigned long long>(args.va_size));
      report.detail = buf;
      return report;
    }
    if (args.va_size != 0) {
      // Highest address the carrier uses: the signal page's last byte.
      const std::uint64_t top = carrier::kCsTrampolineVa + session.page;
      if (top > args.va_size) {
        char buf[256];
        std::snprintf(buf, sizeof buf,
                      "the carrier's window ends at 0x%llx, above the VM's "
                      "va_size 0x%llx",
                      static_cast<unsigned long long>(top),
                      static_cast<unsigned long long>(args.va_size));
        report.detail = buf;
        return report;
      }
    }
  }

  // ---- the dispatch's buffers --------------------------------------------
  //
  // Every per-dispatch buffer is created, filled and only then bound, so the GPU
  // can never see a half-written dispatch: the mapping is what makes a buffer
  // reachable, and all mappings appear in one VM_BIND.
  const std::uint32_t kRead = LGPU_V2_VM_BIND_READ;
  const std::uint32_t kWrite = LGPU_V2_VM_BIND_WRITE;
  const std::uint32_t kExec = LGPU_V2_VM_BIND_EXEC;

  // The pointers this hands out have to stay valid until the bind list is built,
  // so the table is reserved for everything this dispatch creates and a push that
  // would reallocate is refused instead of silently invalidating them.
  session.buffers.reserve(8);
  auto add_buffer = [&](std::uint64_t va, std::uint64_t bytes,
                        std::uint32_t access) -> Buffer* {
    if (session.buffers.size() == session.buffers.capacity()) {
      report.detail = "internal error: the buffer table has no room for another BO";
      return nullptr;
    }
    Buffer buffer;
    buffer.va = va;
    buffer.bytes = round_up(std::max<std::uint64_t>(bytes, 1u), session.page);
    buffer.access = access;
    const int created = gem_create(session.fd, buffer.bytes, &buffer.handle);
    if (created != 0) {
      report.detail = stage_error("GEM_CREATE", created);
      return nullptr;
    }
    void* map = nullptr;
    const int mapped = gem_mmap(session.fd, buffer.handle, buffer.bytes, &map);
    if (mapped != 0) {
      (void)gem_close(session.fd, buffer.handle);
      report.detail = stage_error("GEM_MMAP", mapped);
      return nullptr;
    }
    buffer.map = static_cast<std::uint8_t*>(map);
    session.buffers.push_back(buffer);
    return &session.buffers.back();
  };

  Buffer* stream_bo = add_buffer(kStreamVa, stream.size(), kRead | kExec);
  Buffer* tramp_bo = add_buffer(carrier::kCsTrampolineVa, sizeof kTrampolineWords,
                                kRead | kExec);
  Buffer* text_bo = add_buffer(carrier::kCsTextVa, request.text.size(),
                               kRead | kExec);
  Buffer* kd_bo = add_buffer(carrier::kCsKdVa, kKdBytes, kRead);
  Buffer* kernarg_bo = add_buffer(carrier::kCsKernargVa, kKernargBytes,
                                  kRead | kWrite);
  Buffer* output_bo = add_buffer(carrier::kCsArgVa, request.output_size,
                                 kRead | kWrite);
  Buffer* signal_bo = add_buffer(carrier::kCsSignalVa, session.page,
                                 kRead | kWrite);
  if (stream_bo == nullptr || tramp_bo == nullptr || text_bo == nullptr ||
      kd_bo == nullptr || kernarg_bo == nullptr || output_bo == nullptr ||
      signal_bo == nullptr) {
    return report;
  }

  // Contents.  Order matters only in that all of it happens before the bind.
  std::memcpy(stream_bo->map, stream.data(), stream.size());
  std::memcpy(tramp_bo->map, kTrampolineWords, sizeof kTrampolineWords);
  std::memcpy(text_bo->map, request.text.data(), request.text.size());
  std::memcpy(kd_bo->map, kd_bytes.data(), kd_bytes.size());

  // Kernarg: the output BO's GPU VA first (the producer's first user argument),
  // then the caller's implicit-argument region.
  std::vector<std::uint8_t> kernarg_bytes(kKernargBytes, 0u);
  {
    const std::uint64_t out_va = carrier::kCsArgVa;
    std::memcpy(kernarg_bytes.data(), &out_va, sizeof out_va);
    if (!request.kernarg_tail.empty()) {
      std::memcpy(kernarg_bytes.data() + 8, request.kernarg_tail.data(),
                  request.kernarg_tail.size());
    }
    std::memcpy(kernarg_bo->map, kernarg_bytes.data(), kernarg_bytes.size());
    report.wedge_kernarg = kernarg_bytes;
  }

  // Output: cleared, then the carrier's input window.  A cleared BO is what makes
  // 'the program did not write this offset' visible instead of showing the
  // allocator's leftovers.
  std::memset(output_bo->map, 0, output_bo->bytes);
  for (const auto& preload : request.output_preload) {
    if (static_cast<std::uint64_t>(preload.first) + sizeof preload.second >
        output_bo->bytes) {
      report.detail = "output preload lies outside the output BO";
      return report;
    }
    std::memcpy(output_bo->map + preload.first, &preload.second,
                sizeof preload.second);
  }
  std::memcpy(signal_bo->map, &kSignalArmed, sizeof kSignalArmed);

  // The post-mortem record is complete before anything reaches the device.
  report.wedge_stream = stream;
  report.wedge_kd = kd_bytes;
  {
    char fields[640];
    std::snprintf(
        fields, sizeof fields,
        "api=v2 stream=0x%llx (192B) text=0x%llx kd=0x%llx kernarg=0x%llx "
        "output=0x%llx signal=0x%llx tramp=0x%llx kd_flags=0x%08x "
        "group=%u,%u,%u grid=%u,%u,%u sgprs=%u vgprs=%u lds=%u",
        static_cast<unsigned long long>(kStreamVa),
        static_cast<unsigned long long>(carrier::kCsTextVa),
        static_cast<unsigned long long>(carrier::kCsKdVa),
        static_cast<unsigned long long>(carrier::kCsKernargVa),
        static_cast<unsigned long long>(carrier::kCsArgVa),
        static_cast<unsigned long long>(carrier::kCsSignalVa),
        static_cast<unsigned long long>(carrier::kCsTrampolineVa),
        LOONGVK_KD_FLAGS, request.group[0], request.group[1], request.group[2],
        request.grid[0], request.grid[1], request.grid[2], request.num_sgprs,
        request.num_vgprs, request.shared_segment_size);
    report.wedge_fields = fields;
  }

  // ---- VM_BIND: the only way a mapping exists -----------------------------
  //
  // One request, all operations, and an out syncobj that says the PTEs are
  // written and the invalidate executed.  Waiting on it is what makes the EXEC
  // that follows ordered against the mappings it names; a submission that raced
  // its own bind is the failure this removes.
  {
    std::vector<struct lgpu_v2_vm_bind_op> ops(session.buffers.size());
    for (std::size_t i = 0; i < session.buffers.size(); ++i) {
      const Buffer& buffer = session.buffers[i];
      ops[i].op = LGPU_V2_VM_BIND_OP_MAP;
      ops[i].flags = buffer.access;
      ops[i].bo_handle = buffer.handle;
      ops[i].offset = 0;
      ops[i].range = buffer.bytes;
      ops[i].addr = buffer.va;
    }
    std::uint32_t done = 0;
    int ret = syncobj_create(session.fd, &done);
    if (ret != 0) {
      report.detail = stage_error("SYNCOBJ_CREATE (bind)", ret);
      return report;
    }
    session.syncobjs.push_back(done);
    std::uint32_t out_handles[1] = {done};
    struct lgpu_v2_vm_bind args = {};
    args.vm_id = session.vm_id;
    args.ops = static_cast<std::uint64_t>(
        reinterpret_cast<std::uintptr_t>(ops.data()));
    args.op_count = static_cast<std::uint32_t>(ops.size());
    args.out_syncobjs = static_cast<std::uint64_t>(
        reinterpret_cast<std::uintptr_t>(out_handles));
    args.out_syncobj_count = 1;
    ret = ioctl_call(session.fd, DRM_IOCTL_LGPU_V2_VM_BIND, &args);
    if (ret != 0) {
      report.detail = stage_error("VM_BIND(MAP)", ret);
      return report;
    }
    ret = syncobj_wait_binary(session.fd, done, deadline_ns(request.timeout_ms));
    if (ret != 0) {
      report.detail = stage_error("wait for the VM_BIND completion", ret);
      return report;
    }
  }

  // ---- the native CPIPE queue --------------------------------------------
  {
    struct lgpu_v2_queue_create args = {};
    args.vm_id = session.vm_id;
    args.type = queue_type(queue_choice());
    if (queue_choice() != QueueChoice::Native) {
      // The command-ring class is not the engine this carrier was built on.
      // Measured 2026-11-29: QUEUE_CREATE and EXEC both succeed and the
      // timeline point fires, yet no instruction runs - the read-back equals
      // the host's preload for every arm.  Say so once, at the queue, because
      // a silently empty dispatch looks exactly like a correct one.
      std::fprintf(stderr,
                   "drm: submitting through the command-ring compute class "
                   "(LGPU_V2_QUEUE=%s); a kernel that does not execute it "
                   "returns the staged words unchanged\n",
                   queue_choice() == QueueChoice::Compute ? "compute" : "gfx");
    }
    args.priority = 1;
    const int ret = ioctl_call(session.fd, DRM_IOCTL_LGPU_V2_QUEUE_CREATE, &args);
    if (ret != 0) {
      report.detail = stage_error("QUEUE_CREATE(COMPUTE_NATIVE)", ret);
      return report;
    }
    session.queue_id = args.queue_id;
    session.queue_live = true;
  }

  // ---- EXEC --------------------------------------------------------------
  //
  // One IB, page aligned, naming the stream.  The output is a timeline point:
  // with SUBMIT_SYNCS the two sync pointers address lgpu_v2_sync descriptors and
  // the completion is that point; without the feature the legacy u32 handle form
  // carries the same meaning.
  const bool timeline = (session.features & LGPU_V2_FEATURE_TIMELINE_SYNCS) != 0;
  const std::uint64_t point = 1;
  std::uint32_t exec_sync = 0;
  {
    int ret = syncobj_create(session.fd, &exec_sync);
    if (ret != 0) {
      report.detail = stage_error("SYNCOBJ_CREATE (exec)", ret);
      return report;
    }
    session.syncobjs.push_back(exec_sync);

    struct lgpu_v2_exec_ib ib = {};
    ib.addr = kStreamVa;
    ib.size_dw = static_cast<std::uint32_t>(stream.size() / 4u);

    struct lgpu_v2_sync out_timeline = {};
    out_timeline.handle = exec_sync;
    out_timeline.flags = LGPU_V2_SYNC_TIMELINE;
    out_timeline.point = point;
    std::uint32_t out_handles[1] = {exec_sync};

    struct lgpu_v2_exec args = {};
    args.queue_id = session.queue_id;
    args.ibs = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(&ib));
    args.ib_count = 1;
    if (timeline) {
      args.flags = LGPU_V2_SUBMIT_SYNCS;
      args.out_syncobjs = static_cast<std::uint64_t>(
          reinterpret_cast<std::uintptr_t>(&out_timeline));
    } else {
      args.out_syncobjs = static_cast<std::uint64_t>(
          reinterpret_cast<std::uintptr_t>(out_handles));
    }
    args.out_syncobj_count = 1;

    // CPU stores to the command stream, the descriptor and the kernarg must be
    // visible to the engine before the kernel hands the IB over.  The reference
    // client issues the same barrier in the same place (loonggpu_ioctl.c).
    __sync_synchronize();
    ret = ioctl_call(session.fd, DRM_IOCTL_LGPU_V2_EXEC, &args);
    if (ret != 0) {
      report.detail = stage_error("EXEC", ret);
      return report;
    }
  }

  // ---- completion --------------------------------------------------------
  {
    const std::int64_t deadline = deadline_ns(request.timeout_ms);
    const int ret = timeline
                        ? syncobj_wait_timeline(session.fd, exec_sync, point, deadline)
                        : syncobj_wait_binary(session.fd, exec_sync, deadline);
    if (ret != 0) {
      // -ETIME means the fence did not retire inside the timeout.  The queue is
      // left for the teardown below; the device is reported as wedged, exactly
      // as the v1 path reports a signal that never moved.
      report.status = ComputeSubmitReport::Status::Timeout;
      report.detail = stage_error("wait for dispatch completion", ret);
      // Still report what the signal BO holds: an armed, untouched 1 is the
      // difference between 'the firmware never ran' and 'it ran and wrote'.
      std::uint64_t observed = 0;
      std::memcpy(&observed, signal_bo->map, sizeof observed);
      report.signal_value = observed;
      return report;
    }
    // The value the backend waited on.  See drm_v2.hpp: the device does not
    // write the carrier's signal word in v2, so the completion token is the
    // timeline point itself.
    report.signal_value = point;
    if (request.dump_signal) {
      report.signal_raw.assign(signal_bo->map, signal_bo->map + signal_bo->bytes);
    }
  }

  // ---- readback ----------------------------------------------------------
  report.output.assign(output_bo->map,
                       output_bo->map + static_cast<std::ptrdiff_t>(
                                              request.output_size));

  // The queue is destroyed by the teardown, which runs on the way out of this
  // function with the dispatch already retired.
  report.status = ComputeSubmitReport::Status::Clean;
  return report;
}


// ---- the graphics (GS-ring) submission -----------------------------------
//
// The fragment carrier's control packet names six fixed resource VAs and one
// program VA, and drm.cpp builds it.  A v2 VM binds exactly those addresses,
// creates a GFX queue and EXECs the packet as one IB - the same buffer layout
// the v1 submit_once produces, expressed in the UAPI the loaded module speaks.
// Nothing here interprets the packet; a difference in what it means is a
// packet question, not a transport one.
PsSubmitReport submit_ps_staged(const std::vector<std::uint8_t>& fs_bytes,
                                const std::vector<std::uint32_t>& ib_words,
                                const std::vector<std::uint8_t>& arg_bytes,
                                std::uint32_t result_bytes,
                                std::uint32_t timeout_ms) {
  PsSubmitReport report;
  report.status = PsStatus::Rejected;
  if (ib_words.empty()) {
    report.detail = "empty packet stream";
    return report;
  }
  Session session;
  for (const char* node : kRenderNodes) {
    session.fd = ::open(node, O_RDWR | O_CLOEXEC);
    if (session.fd >= 0) break;
  }
  if (session.fd < 0) {
    report.detail = stage_error("open render node", -errno);
    return report;
  }
  {
    std::uint64_t family = 0, page = 0;
    int ret = query_one(session.fd, LGPU_V2_PARAM_FAMILY, &family);
    if (ret != 0) {
      report.detail = stage_error("DEVICE_QUERY(FAMILY) [v1 kernel?]", ret);
      return report;
    }
    ret = query_one(session.fd, LGPU_V2_PARAM_GPU_PAGE_SIZE, &page);
    if (ret != 0) {
      report.detail = stage_error("DEVICE_QUERY(GPU_PAGE_SIZE)", ret);
      return report;
    }
    ret = query_one(session.fd, LGPU_V2_PARAM_FEATURES, &session.features);
    if (ret != 0) {
      report.detail = stage_error("DEVICE_QUERY(FEATURES)", ret);
      return report;
    }
    if (page == 0 || (page & (page - 1)) != 0) {
      report.detail = "DEVICE_QUERY(GPU_PAGE_SIZE) is not a power of two";
      return report;
    }
    session.page = static_cast<std::uint32_t>(page);
    if ((session.features & LGPU_V2_FEATURE_VM_BIND) == 0) {
      report.detail = "DEVICE_QUERY(FEATURES) does not advertise VM_BIND";
      return report;
    }
  }
  {
    struct lgpu_v2_vm_create args = {};
    const int ret = ioctl_call(session.fd, DRM_IOCTL_LGPU_V2_VM_CREATE, &args);
    if (ret != 0) {
      report.detail = stage_error("VM_CREATE", ret);
      return report;
    }
    session.vm_id = args.vm_id;
    session.vm_live = true;
    if (args.va_gpu_base != 0) {
      char buf[256];
      std::snprintf(buf, sizeof buf,
                    "VM_CREATE returned va_gpu_base=0x%llx, so the packet's "
                    "fixed GPU addresses would shift",
                    static_cast<unsigned long long>(args.va_gpu_base));
      report.detail = buf;
      return report;
    }
    // Highest address the fragment carrier names.
    const std::uint64_t top = carrier::kTrampolineVa + session.page;
    if (args.va_size != 0 && top > args.va_size) {
      char buf[256];
      std::snprintf(buf, sizeof buf,
                    "the carrier's window ends at 0x%llx, above va_size 0x%llx",
                    static_cast<unsigned long long>(top),
                    static_cast<unsigned long long>(args.va_size));
      report.detail = buf;
      return report;
    }
  }
  const std::uint32_t kRead = LGPU_V2_VM_BIND_READ;
  const std::uint32_t kWrite = LGPU_V2_VM_BIND_WRITE;
  const std::uint32_t kExec = LGPU_V2_VM_BIND_EXEC;
  auto add = [&](std::uint64_t va, std::size_t bytes,
                 std::uint32_t access) -> Buffer* {
    Buffer buffer;
    buffer.va = va;
    buffer.bytes = (static_cast<std::uint64_t>(bytes) + session.page - 1) /
                   session.page * session.page;
    if (buffer.bytes == 0) buffer.bytes = session.page;
    buffer.access = access;
    std::uint32_t handle = 0;
    int ret = gem_create(session.fd, buffer.bytes, &handle);
    if (ret != 0) {
      report.detail = stage_error("GEM_CREATE", ret);
      return nullptr;
    }
    void* map = nullptr;
    ret = gem_mmap(session.fd, handle, buffer.bytes, &map);
    if (ret != 0) {
      (void)gem_close(session.fd, handle);
      report.detail = stage_error("GEM_MMAP", ret);
      return nullptr;
    }
    buffer.handle = handle;
    buffer.map = static_cast<std::uint8_t*>(map);
    session.buffers.push_back(buffer);
    return &session.buffers.back();
  };
  Buffer* arg = add(carrier::PsControlPacket::resource_address(0),
                    arg_bytes.size(), kRead | kWrite);
  Buffer* tramp = add(carrier::kTrampolineVa, sizeof kTrampolineWords,
                      kRead | kExec);
  Buffer* image = add(carrier::PsControlPacket::resource_address(1),
                      carrier::PsControlPacket::kImageSize, kRead | kWrite);
  Buffer* vs = add(carrier::PsControlPacket::resource_address(2),
                   carrier::generated::kPsControlVsSize, kRead | kExec);
  Buffer* fs = add(carrier::PsControlPacket::resource_address(3),
                   fs_bytes.size(), kRead | kExec);
  Buffer* ib = add(carrier::PsControlPacket::resource_address(4),
                   ib_words.size() * sizeof(std::uint32_t), kRead);
  Buffer* scratch = add(carrier::PsControlPacket::resource_address(5), 64,
                        kRead | kWrite);
  if (arg == nullptr || tramp == nullptr || image == nullptr || vs == nullptr ||
      fs == nullptr || ib == nullptr || scratch == nullptr) {
    return report;
  }
  std::memset(arg->map, 0, arg->bytes);
  std::memcpy(arg->map, arg_bytes.data(),
              std::min<std::size_t>(arg_bytes.size(), arg->bytes));
  std::memcpy(tramp->map, kTrampolineWords, sizeof kTrampolineWords);
  std::memset(image->map, 0xcd, image->bytes);
  std::memcpy(vs->map, carrier::generated::kPsControlVs,
              std::min<std::size_t>(carrier::generated::kPsControlVsSize,
                                    vs->bytes));
  std::memcpy(fs->map, fs_bytes.data(),
              std::min<std::size_t>(fs_bytes.size(), fs->bytes));
  std::memcpy(ib->map, ib_words.data(), ib_words.size() * sizeof(std::uint32_t));
  std::memset(scratch->map, 0xa5, scratch->bytes);
  {
    std::vector<struct lgpu_v2_vm_bind_op> ops(session.buffers.size());
    for (std::size_t i = 0; i < session.buffers.size(); ++i) {
      const Buffer& buffer = session.buffers[i];
      ops[i].op = LGPU_V2_VM_BIND_OP_MAP;
      ops[i].flags = buffer.access;
      ops[i].bo_handle = buffer.handle;
      ops[i].offset = 0;
      ops[i].range = buffer.bytes;
      ops[i].addr = buffer.va;
    }
    std::uint32_t done = 0;
    int ret = syncobj_create(session.fd, &done);
    if (ret != 0) {
      report.detail = stage_error("SYNCOBJ_CREATE (bind)", ret);
      return report;
    }
    session.syncobjs.push_back(done);
    std::uint32_t out_handles[1] = {done};
    struct lgpu_v2_vm_bind args = {};
    args.vm_id = session.vm_id;
    args.ops = static_cast<std::uint64_t>(
        reinterpret_cast<std::uintptr_t>(ops.data()));
    args.op_count = static_cast<std::uint32_t>(ops.size());
    args.out_syncobjs = static_cast<std::uint64_t>(
        reinterpret_cast<std::uintptr_t>(out_handles));
    args.out_syncobj_count = 1;
    ret = ioctl_call(session.fd, DRM_IOCTL_LGPU_V2_VM_BIND, &args);
    if (ret != 0) {
      report.detail = stage_error("VM_BIND(MAP)", ret);
      return report;
    }
    ret = syncobj_wait_binary(session.fd, done, deadline_ns(timeout_ms));
    if (ret != 0) {
      report.detail = stage_error("wait for the VM_BIND completion", ret);
      return report;
    }
  }
  {
    struct lgpu_v2_queue_create args = {};
    args.vm_id = session.vm_id;
    // The packet is the same command stream either way: GFX and COMPUTE are
    // scheduling classes on one ring, so which class accepts it is a property
    // of the kernel, not of the packet.
    args.type = queue_type(queue_choice());
    args.priority = 1;
    const int ret = ioctl_call(session.fd, DRM_IOCTL_LGPU_V2_QUEUE_CREATE, &args);
    if (ret != 0) {
      report.detail = stage_error("QUEUE_CREATE(GFX)", ret);
      return report;
    }
    session.queue_id = args.queue_id;
    session.queue_live = true;
  }
  const bool timeline = (session.features & LGPU_V2_FEATURE_TIMELINE_SYNCS) != 0;
  const std::uint64_t point = 1;
  {
    std::uint32_t exec_sync = 0;
    int ret = syncobj_create(session.fd, &exec_sync);
    if (ret != 0) {
      report.detail = stage_error("SYNCOBJ_CREATE (exec)", ret);
      return report;
    }
    session.syncobjs.push_back(exec_sync);
    struct lgpu_v2_exec_ib exec_ib = {};
    exec_ib.addr = carrier::PsControlPacket::resource_address(4);
    exec_ib.size_dw = static_cast<std::uint32_t>(ib_words.size());

    struct lgpu_v2_sync out_timeline = {};
    out_timeline.handle = exec_sync;
    out_timeline.flags = LGPU_V2_SYNC_TIMELINE;
    out_timeline.point = point;
    std::uint32_t out_handles[1] = {exec_sync};
    struct lgpu_v2_exec args = {};
    args.queue_id = session.queue_id;
    args.ibs = static_cast<std::uint64_t>(
        reinterpret_cast<std::uintptr_t>(&exec_ib));
    args.ib_count = 1;
    if (std::getenv("LGPU_V2_DEBUG") != nullptr) {
      std::fprintf(stderr,
                   "drm: ps exec q=%u flags=%u count=%u in=%u out=%u pad=%u "
                   "ext=0x%llx addr=0x%llx dw=%u\n",
                   args.queue_id, args.flags, args.ib_count,
                   args.in_syncobj_count, args.out_syncobj_count, args.pad,
                   static_cast<unsigned long long>(args.extensions),
                   static_cast<unsigned long long>(exec_ib.addr),
                   exec_ib.size_dw);
    }
    if (timeline) {
      args.flags = LGPU_V2_SUBMIT_SYNCS;
      args.out_syncobjs = static_cast<std::uint64_t>(
          reinterpret_cast<std::uintptr_t>(&out_timeline));
    } else {
      args.out_syncobjs = static_cast<std::uint64_t>(
          reinterpret_cast<std::uintptr_t>(out_handles));
    }
    args.out_syncobj_count = 1;
    __sync_synchronize();
    ret = ioctl_call(session.fd, DRM_IOCTL_LGPU_V2_EXEC, &args);
    if (ret != 0) {
      report.detail = stage_error("EXEC", ret);
      return report;
    }
    if (timeline) {
      ret = syncobj_wait_timeline(session.fd, exec_sync, point,
                                  deadline_ns(timeout_ms));
    } else {
      ret = syncobj_wait_binary(session.fd, exec_sync, deadline_ns(timeout_ms));
    }
    if (ret != 0) {
      report.status = PsStatus::Timeout;
      report.detail = stage_error("wait for the submission", ret);
      return report;
    }
    report.ts_end = point;
  }
  const std::size_t want = std::min<std::size_t>(
      result_bytes == 0 ? arg_bytes.size() : result_bytes, arg->bytes);
  report.result.assign(arg->map, arg->map + want);
  report.status = PsStatus::Clean;
  return report;
}

bool available_for_graphics(std::string& why) {
  struct Cached {
    bool ok = false;
    std::string why;
  };
  static const Cached cached = [] {
    Cached result;
    Session session;
    for (const char* node : kRenderNodes) {
      session.fd = ::open(node, O_RDWR | O_CLOEXEC);
      if (session.fd >= 0) break;
    }
    if (session.fd < 0) {
      result.why = stage_error("open render node", -errno);
      return result;
    }
    std::uint64_t family = 0;
    int ret = query_one(session.fd, LGPU_V2_PARAM_FAMILY, &family);
    if (ret != 0) {
      result.why = stage_error("DEVICE_QUERY(FAMILY) [v1 kernel?]", ret);
      return result;
    }
    std::uint64_t features = 0;
    ret = query_one(session.fd, LGPU_V2_PARAM_FEATURES, &features);
    if (ret != 0) {
      result.why = stage_error("DEVICE_QUERY(FEATURES)", ret);
      return result;
    }
    if ((features & LGPU_V2_FEATURE_VM_BIND) == 0) {
      result.why = "DEVICE_QUERY(FEATURES) does not advertise VM_BIND";
      return result;
    }
    result.ok = true;
    return result;
  }();
  why = cached.why;
  return cached.ok;
}
}  // namespace v2

#else  // !LGPU_HAVE_DRM_V2

namespace v2 {

bool available(std::string& why) {
  why =
      "this build has no v2 backend: <drm/drm.h> was not found, so the v2 UAPI "
      "ioctl numbers cannot be formed (drm_v2.cpp)";
  return false;
}

ComputeSubmitReport submit_compute(const ComputeSubmitRequest& request) {
  ComputeSubmitReport report;
  report.status = ComputeSubmitReport::Status::Rejected;
  report.detail =
      "this build has no v2 backend: <drm/drm.h> was not found, so the v2 UAPI "
      "ioctl numbers cannot be formed (drm_v2.cpp)";
  (void)request;
  return report;
}


bool available_for_graphics(std::string& why) {
  why =
      "this build has no v2 backend: <drm/drm.h> was not found, so the v2 UAPI "
      "ioctl numbers cannot be formed (drm_v2.cpp)";
  return false;
}

PsSubmitReport submit_ps_staged(const std::vector<std::uint8_t>&,
                                const std::vector<std::uint32_t>&,
                                const std::vector<std::uint8_t>&,
                                std::uint32_t, std::uint32_t) {
  PsSubmitReport report;
  report.status = PsStatus::Rejected;
  report.detail =
      "this build has no v2 backend: <drm/drm.h> was not found, so the v2 UAPI "
      "ioctl numbers cannot be formed (drm_v2.cpp)";
  return report;
}

}  // namespace v2

#endif  // LGPU_HAVE_DRM_V2

}  // namespace lgpu::drm
