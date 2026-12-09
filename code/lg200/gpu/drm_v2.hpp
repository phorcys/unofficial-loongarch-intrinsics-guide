#pragma once

// v2 DRM submit backend for the LG200 compute carrier.
//
// THE PROBLEM THIS SOLVES
// The loaded kernel module is v2: a gpuvm / VM_BIND / EXEC / syncobj model with
// no user queue and no LOONGGPU_INFO_ACCEL_WORKING, so libdrm_loonggpu's v1
// device initialisation fails with EINVAL and drm.cpp's v1 submit path cannot
// be used at all.  This backend speaks the v2 UAPI directly (no libdrm) and
// implements the same public contract: submit one compute dispatch, wait for
// completion, hand back the arg BO contents.
//
// SELECTION
//   LGPU_DRM_API=v1     always use drm.cpp's v1 (libdrm) path
//   LGPU_DRM_API=v2     always use this backend; a probe that fails is an
//                       error, never a silent fallback
//   LGPU_DRM_API=auto   probe once, use v2 when the kernel speaks it, else v1
//                       (the default; the variable may also be unset)
// Anything else is reported on stderr and treated as 'auto'.  The probe is
// open(render node) + DEVICE_QUERY(FAMILY) + DEVICE_QUERY(FEATURES) with
// FEATURE_VM_BIND and FEATURE_COMPUTE_QUEUE set; it creates no VM, so it cannot
// consume a VM slot.  A probe failure is the only thing that falls back: once
// v2 is selected, a submission failure is reported as-is, because retrying the
// same dispatch through another backend is not a diagnosis.
//
// WHAT THE BACKEND DOES (in this order, see drm_v2.cpp for the reasoning)
//   open render node -> DEVICE_QUERY (va_bits, page size, features)
//   -> VM_CREATE (require va_gpu_base == 0) -> GEM_CREATE + GEM_MMAP for every
//   buffer -> VM_BIND them at the VAs compute_va_layout() publishes ->
//   QUEUE_CREATE(COMPUTE_NATIVE) -> EXEC(one page-aligned IB, timeline out) ->
//   wait -> read back -> teardown (queue, VM, GEMs, fd).  One submission per
//   process, like the v1 path.
//
// COMPLETION TOKEN
// ComputeSubmitReport::signal_value carries the value the backend WAITED on:
// the EXEC output timeline point (1 for a one-shot submission).  The v1 path
// instead reports the AQL completion word, which the firmware decrements from
// an armed 1 to 0.  The v2 kernel builds its OWN dispatch signal in the VM's
// MQ page and REQUIRES the stream's SBMT signal to be zero
// (loonggpu_mcs_launch_valid in loonggpu_exec.c rejects a non-zero one), so the
// signal BO at compute_va_layout().signal is never written by the device.  It
// is still mapped and armed with 1, and dump_signal returns its bytes, so that
// 'the firmware did not write it' is an observation rather than an assumption.

#include "drm.hpp"

#include <string>

namespace lgpu::drm {

// Which submit backend the compute path uses.  Resolved once per process from
// LGPU_DRM_API (see the file comment above).
enum class DrmApi {
  Auto,  // try v2, fall back to v1 when the kernel does not speak it
  V1,    // libdrm_loonggpu (drm.cpp)
  V2,    // this backend
};

// The process's selection, parsed once.  Never throws, never opens a device.
DrmApi selected_api();
// The selection's spelling as resolved ('auto' resolves to the API in use only
// after a probe; this returns the requested spelling).
const char* api_name(DrmApi api);

namespace v2 {

// Whether the graphics (GS-ring) queue can be used: VM_BIND is the only
// requirement, because the fragment carrier needs no native compute queue.
bool available_for_graphics(std::string& why);

// The fragment carrier's submission.  drm.cpp builds the packet, the IB and the
// argument window; this binds them at the fixed addresses the packet names,
// creates a GFX queue and EXECs the packet as one IB.
PsSubmitReport submit_ps_staged(const std::vector<std::uint8_t>& fs_bytes,
                                const std::vector<std::uint32_t>& ib_words,
                                const std::vector<std::uint8_t>& arg_bytes,
                                std::uint32_t result_bytes,
                                std::uint32_t timeout_ms);

// Whether the loaded kernel speaks the v2 UAPI this backend implements, i.e.
// whether a submission through it can be attempted at all.  On false, `why`
// carries the exact failing step and errno.  Cached after the first call.
bool available(std::string& why);

// One compute dispatch through the v2 UAPI.  Same request/response contract as
// submit_compute(); `request.persistent_session` is ignored (this backend opens
// and tears down one DRM file per submission, which is the isolation the
// hardware rules ask for).
ComputeSubmitReport submit_compute(const ComputeSubmitRequest& request);

}  // namespace v2
}  // namespace lgpu::drm
