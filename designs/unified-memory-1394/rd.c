/* Read-bandwidth kernel for the 1394 probe: every thread streams a grid-strided slice of the buffer
   (4 independent 16-byte loads in flight) and XOR-folds it, so the loads cannot be elided. */
typedef unsigned v4 __attribute__((ext_vector_type(4)));
#define G __attribute__((address_space(1)))

__attribute__((amdgpu_kernel)) void rd(G const v4 *p, unsigned long n, G unsigned *out, unsigned long gs) {
    unsigned long gid = (unsigned long)__builtin_amdgcn_workgroup_id_x() * 256 + __builtin_amdgcn_workitem_id_x();
    v4 a = 0, b = 0, c = 0, d = 0;
    unsigned long i = gid;
    for (; i + 3 * gs < n; i += 4 * gs) {
        a ^= p[i];
        b ^= p[i + gs];
        c ^= p[i + 2 * gs];
        d ^= p[i + 3 * gs];
    }
    for (; i < n; i += gs) a ^= p[i];
    v4 r = a ^ b ^ c ^ d;
    out[gid] = r.x ^ r.y ^ r.z ^ r.w;
}
