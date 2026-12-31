// What the client remembers of a plan, to know the size of the host data.
#pragma once
#ifdef __cplusplus
void gvirtus_fft_plan(int plan, int type, long long batch, int rank, const int *n, long long idist = 0, long long odist = 0);
void gvirtus_fft_plan(int plan, int type, long long batch, int rank, const long long *n, long long idist = 0,
                      long long odist = 0);
void gvirtus_fft_extents(int plan, int type, long long batch, long long nx, long long ny, long long nz);
// Devices of a plan, one unless the program said otherwise.
void gvirtus_fft_devices(int plan, int count);
size_t gvirtus_fft_devices(int plan);
#endif
