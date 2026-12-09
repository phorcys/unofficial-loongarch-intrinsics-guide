/* SPDX-License-Identifier: MIT
 *
 * Transcribed v2 LoongGPU DRM UAPI for the runner's own submit backend.
 *
 * WHY THIS FILE EXISTS
 * The loaded kernel module speaks the v2 UAPI (/home/lin/work/src/loonggpu/
 * src/mesa-v2-lco/include/drm-uapi/loonggpu_drm.h, synced from
 * loonggpu-dkms-v2/include/uapi/drm/loonggpu_drm.h).  The runner has to be
 * buildable without libdrm_loonggpu's headers at all - the whole point of the
 * v2 path is that it needs no libdrm - so the twelve ioctls it uses are
 * transcribed here instead of being included from either libdrm's v1
 * <loonggpu_drm.h> (different structs under the SAME names, so the two cannot
 * be mixed) or from the Mesa checkout (a build dependency on another tree).
 *
 * RULES FOR EDITING
 *  - field order, widths and names follow the UAPI exactly; every struct is
 *    pinned by a static_assert on its size, so a transcription slip is a
 *    compile error rather than a silently different ioctl argument;
 *  - the names are prefixed (lgpu_v2_*) purely so this header can never
 *    collide with libdrm's v1 structs of the same shape; the ioctl NUMBER
 *    only depends on the struct size, which the asserts check;
 *  - DRM_IOCTL_* need <drm/drm.h> for DRM_IOWR/DRM_IOW and DRM_COMMAND_BASE.
 *    When that header is absent the ioctl macros are omitted and the backend
 *    compiles to a stub (see drm_v2.cpp), which keeps a libdrm-less build
 *    working.  Nothing else here depends on libdrm.
 */
#ifndef LGPU_LOONGGPU_UAPI_V2_H
#define LGPU_LOONGGPU_UAPI_V2_H

#include <stdint.h>

#if defined(__has_include)
#  if __has_include(<drm/drm.h>)
#    include <drm/drm.h>
#    define LGPU_V2_HAVE_DRM_UAPI 1
#  endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------- device query --------------------------- */

enum lgpu_v2_param {
  LGPU_V2_PARAM_FAMILY = 0x01,
  LGPU_V2_PARAM_NUM_CU,
  LGPU_V2_PARAM_VA_BITS,
  LGPU_V2_PARAM_GPU_PAGE_SIZE,
  LGPU_V2_PARAM_VRAM_SIZE,
  LGPU_V2_PARAM_GTT_SIZE,
  LGPU_V2_PARAM_MAX_QUEUES,
  LGPU_V2_PARAM_FEATURES,
  LGPU_V2_PARAM_MAX_VMS,
  LGPU_V2_PARAM_GPU_TIMESTAMP,
  LGPU_V2_PARAM_COMPUTE_MAX_PROCESSES,
  LGPU_V2_PARAM_COMPUTE_MAX_QUEUES_PER_VM,
};

#define LGPU_V2_FEATURE_VM_BIND        (1ULL << 0)
#define LGPU_V2_FEATURE_COMPUTE_QUEUE  (1ULL << 1)
#define LGPU_V2_FEATURE_SCANOUT        (1ULL << 2)
#define LGPU_V2_FEATURE_BPIPE_QUEUE    (1ULL << 3)
#define LGPU_V2_FEATURE_XDMA_QUEUE     (1ULL << 4)
#define LGPU_V2_FEATURE_TIMELINE_SYNCS (1ULL << 5)
#define LGPU_V2_FEATURE_LARGE_SYNC_INPUTS (1ULL << 6)
#define LGPU_V2_FEATURE_ASYNC_BIND     (1ULL << 7)
#define LGPU_V2_FEATURE_VM_BIND_CANCEL (1ULL << 8)
#define LGPU_V2_FEATURE_EXEC_VA_SCOPE  (1ULL << 9)
#define LGPU_V2_FEATURE_EXEC_DEP_ERROR_FENCE (1ULL << 10)
#define LGPU_V2_FEATURE_GPU_TIMESTAMP  (1ULL << 11)

struct lgpu_v2_device_query {
  uint64_t param;
  uint64_t value;
  uint64_t extensions;
};
static_assert(sizeof(struct lgpu_v2_device_query) == 24, "UAPI size");

/* ----------------------------------- GEM -------------------------------- */

#define LGPU_V2_GEM_CREATE_DEVICE_LOCAL (1ULL << 0)
#define LGPU_V2_GEM_CREATE_SCANOUT      (1ULL << 1)
#define LGPU_V2_GEM_CREATE_NO_CPU_MAP   (1ULL << 2)
#define LGPU_V2_GEM_CREATE_CPU_CACHED   (1ULL << 3)

struct lgpu_v2_gem_create {
  uint64_t size;
  uint64_t alignment;
  uint64_t flags;
  uint32_t region_mask;
  uint32_t preferred_region;
  uint32_t handle;
  uint32_t pad;
  uint64_t extensions;
};
static_assert(sizeof(struct lgpu_v2_gem_create) == 48, "UAPI size");

struct lgpu_v2_gem_mmap {
  uint32_t handle;
  uint32_t pad;
  uint64_t offset;
  uint64_t extensions;
};
static_assert(sizeof(struct lgpu_v2_gem_mmap) == 24, "UAPI size");

/* ------------------------------------ VM -------------------------------- */

#define LGPU_V2_VM_CREATE_LOW_VA (1ULL << 0)

struct lgpu_v2_vm_create {
  uint64_t flags;
  uint32_t vm_id;
  uint32_t pad;
  uint64_t va_gpu_base;
  uint64_t va_size;
  uint64_t extensions;
};
static_assert(sizeof(struct lgpu_v2_vm_create) == 40, "UAPI size");

struct lgpu_v2_vm_destroy {
  uint32_t vm_id;
  uint32_t pad;
  uint64_t extensions;
};
static_assert(sizeof(struct lgpu_v2_vm_destroy) == 16, "UAPI size");

/* ---------------------------------- VM_BIND ----------------------------- */

#define LGPU_V2_VM_BIND_OP_MAP     0x0
#define LGPU_V2_VM_BIND_OP_UNMAP   0x1
#define LGPU_V2_VM_BIND_OP_REPLACE 0x2

#define LGPU_V2_VM_BIND_READ  (1U << 0)
#define LGPU_V2_VM_BIND_WRITE (1U << 1)
#define LGPU_V2_VM_BIND_EXEC  (1U << 2)

struct lgpu_v2_vm_bind_op {
  uint32_t op;
  uint32_t flags;
  uint32_t bo_handle;
  uint32_t pad;
  uint64_t offset;
  uint64_t range;
  uint64_t addr;
  uint64_t pad2;
};
static_assert(sizeof(struct lgpu_v2_vm_bind_op) == 48, "UAPI size");

#define LGPU_V2_MAX_SYNC_INPUTS 4096
#define LGPU_V2_SUBMIT_SYNCS (1U << 0)
#define LGPU_V2_SYNC_TIMELINE (1U << 0)

struct lgpu_v2_sync {
  uint32_t handle;
  uint32_t flags;
  uint64_t point;
};
static_assert(sizeof(struct lgpu_v2_sync) == 16, "UAPI size");

struct lgpu_v2_vm_bind {
  uint32_t vm_id;
  uint32_t flags;
  uint64_t ops;
  uint32_t op_count;
  uint32_t pad;
  uint64_t in_syncobjs;
  uint32_t in_syncobj_count;
  uint32_t out_syncobj_count;
  uint64_t out_syncobjs;
  uint64_t extensions;
};
static_assert(sizeof(struct lgpu_v2_vm_bind) == 56, "UAPI size");

/* ---------------------------------- queue ------------------------------- */

enum lgpu_v2_queue_type {
  LGPU_V2_QUEUE_GFX = 0,
  LGPU_V2_QUEUE_COMPUTE,
  LGPU_V2_QUEUE_BPIPE,
  LGPU_V2_QUEUE_XDMA,
  LGPU_V2_QUEUE_COMPUTE_NATIVE,
};

struct lgpu_v2_queue_create {
  uint32_t vm_id;
  uint32_t type;
  uint32_t priority;
  uint32_t flags;
  uint32_t queue_id;
  uint32_t pad;
  uint64_t extensions;
};
static_assert(sizeof(struct lgpu_v2_queue_create) == 32, "UAPI size");

struct lgpu_v2_queue_destroy {
  uint32_t queue_id;
  uint32_t pad;
  uint64_t extensions;
};
static_assert(sizeof(struct lgpu_v2_queue_destroy) == 16, "UAPI size");

/* ----------------------------------- EXEC ------------------------------- */

struct lgpu_v2_exec_ib {
  uint64_t addr;
  uint64_t pad;
  uint32_t size_dw;
  uint32_t flags;
};
static_assert(sizeof(struct lgpu_v2_exec_ib) == 24, "UAPI size");

struct lgpu_v2_exec {
  uint32_t queue_id;
  uint32_t flags;
  uint64_t ibs;
  uint32_t ib_count;
  uint32_t pad;
  uint64_t in_syncobjs;
  uint64_t out_syncobjs;
  uint32_t in_syncobj_count;
  uint32_t out_syncobj_count;
  uint64_t extensions;
};
static_assert(sizeof(struct lgpu_v2_exec) == 56, "UAPI size");

#ifdef __cplusplus
}  /* extern "C" */
#endif

/* ---------------------------------- ioctls ------------------------------ */

#define LGPU_V2_IOCTL_DEVICE_QUERY 0x00
#define LGPU_V2_IOCTL_GEM_CREATE   0x01
#define LGPU_V2_IOCTL_GEM_MMAP     0x02
#define LGPU_V2_IOCTL_VM_CREATE    0x03
#define LGPU_V2_IOCTL_VM_DESTROY   0x04
#define LGPU_V2_IOCTL_VM_BIND      0x05
#define LGPU_V2_IOCTL_QUEUE_CREATE 0x06
#define LGPU_V2_IOCTL_QUEUE_DESTROY 0x07
#define LGPU_V2_IOCTL_EXEC         0x08

#ifdef LGPU_V2_HAVE_DRM_UAPI
#define DRM_IOCTL_LGPU_V2_DEVICE_QUERY                                \
  DRM_IOWR(DRM_COMMAND_BASE + LGPU_V2_IOCTL_DEVICE_QUERY,           \
           struct lgpu_v2_device_query)
#define DRM_IOCTL_LGPU_V2_GEM_CREATE                                  \
  DRM_IOWR(DRM_COMMAND_BASE + LGPU_V2_IOCTL_GEM_CREATE,             \
           struct lgpu_v2_gem_create)
#define DRM_IOCTL_LGPU_V2_GEM_MMAP                                    \
  DRM_IOWR(DRM_COMMAND_BASE + LGPU_V2_IOCTL_GEM_MMAP,               \
           struct lgpu_v2_gem_mmap)
#define DRM_IOCTL_LGPU_V2_VM_CREATE                                   \
  DRM_IOWR(DRM_COMMAND_BASE + LGPU_V2_IOCTL_VM_CREATE,              \
           struct lgpu_v2_vm_create)
#define DRM_IOCTL_LGPU_V2_VM_DESTROY                                  \
  DRM_IOW(DRM_COMMAND_BASE + LGPU_V2_IOCTL_VM_DESTROY,              \
          struct lgpu_v2_vm_destroy)
#define DRM_IOCTL_LGPU_V2_VM_BIND                                     \
  DRM_IOWR(DRM_COMMAND_BASE + LGPU_V2_IOCTL_VM_BIND,                \
           struct lgpu_v2_vm_bind)
#define DRM_IOCTL_LGPU_V2_QUEUE_CREATE                                \
  DRM_IOWR(DRM_COMMAND_BASE + LGPU_V2_IOCTL_QUEUE_CREATE,           \
           struct lgpu_v2_queue_create)
#define DRM_IOCTL_LGPU_V2_QUEUE_DESTROY                               \
  DRM_IOW(DRM_COMMAND_BASE + LGPU_V2_IOCTL_QUEUE_DESTROY,           \
          struct lgpu_v2_queue_destroy)
#define DRM_IOCTL_LGPU_V2_EXEC                                        \
  DRM_IOWR(DRM_COMMAND_BASE + LGPU_V2_IOCTL_EXEC,                   \
           struct lgpu_v2_exec)
#endif /* LGPU_V2_HAVE_DRM_UAPI */

#endif /* LGPU_LOONGGPU_UAPI_V2_H */
