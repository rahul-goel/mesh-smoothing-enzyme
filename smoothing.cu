/*
 * Mesh smoothing via Enzyme autodiff — CUDA version
 * GPU-accelerated port of smoothing.cpp
 *
 * Edge mode (default):
 *   E(V) = sum_{(i,j) in edges} || v_i - v_j ||^2
 *
 * Area mode (--area):
 *   E(V) = sum_{(a,b,c) in faces} 0.5 * || (x_b-x_a) x (x_c-x_a) ||
 *
 * Each edge/face is processed by a separate CUDA thread.
 * Enzyme differentiates per-element device functions; gradients are
 * scattered back to the global buffer via atomicAdd.
 *
 * Usage:
 *   ./smoothing_cuda [--input mesh.obj] [--output prefix] [--iter 200]
 *                    [--lr 0.05] [--save-every 5] [--area]
 *
 * If --input is omitted a 10x10 grid with a sin bump is used.
 */

/* ---------- Enzyme device-side declarations ---------- */
int __device__ enzyme_dup;
int __device__ enzyme_const;

template <typename... T>
__device__ void __enzyme_autodiff(T...);

/* ---------- Standard includes ---------- */
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <utility>
#include <vector>

extern "C" {
#define TINYOBJ_LOADER_C_IMPLEMENTATION
#include "tinyobj_loader_c.h"
}

/* ---------- CUDA error checking ---------- */
#define CUDA_CHECK(call) do {                                          \
    cudaError_t err = (call);                                          \
    if (err != cudaSuccess) {                                          \
        fprintf(stderr, "CUDA error at %s:%d: %s\n",                  \
                __FILE__, __LINE__, cudaGetErrorString(err));          \
        exit(1);                                                       \
    }                                                                  \
} while (0)

static constexpr int BLOCK_SIZE = 256;

/* =========================================================================
 * Device: per-element energy functions (operate on gathered local data)
 *
 * These are what Enzyme differentiates. Each thread gathers the vertex
 * positions it needs into a small local array, calls __enzyme_autodiff
 * on one of these functions, then scatters the resulting gradient via
 * atomicAdd.
 * ========================================================================= */

/* Edge energy for a single edge: || v_a - v_b ||^2
 * lp layout: [ax, ay, az, bx, by, bz]  (6 floats) */
__device__ float edge_energy_elem(float *lp)
{
    float dx = lp[0] - lp[3];
    float dy = lp[1] - lp[4];
    float dz = lp[2] - lp[5];
    return dx*dx + dy*dy + dz*dz;
}

/* Area energy for a single face: 0.5 * || (b-a) x (c-a) ||
 * lp layout: [ax, ay, az, bx, by, bz, cx, cy, cz]  (9 floats) */
__device__ float area_energy_elem(float *lp)
{
    float d0x = lp[3] - lp[0], d1x = lp[6] - lp[0];
    float d0y = lp[4] - lp[1], d1y = lp[7] - lp[1];
    float d0z = lp[5] - lp[2], d1z = lp[8] - lp[2];

    float nx = d0y*d1z - d0z*d1y;
    float ny = d0z*d1x - d0x*d1z;
    float nz = d0x*d1y - d0y*d1x;

    return 0.5f * sqrtf(nx*nx + ny*ny + nz*nz);
}

/* =========================================================================
 * Kernels: gradient computation via Enzyme
 *   gather vertex positions  -->  __enzyme_autodiff  -->  atomicAdd scatter
 * ========================================================================= */

__global__ void grad_edge_kernel(const float *pos, float *grad,
                                 const int *edges, int n_edges)
{
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n_edges) return;

    int a = edges[2*e], b = edges[2*e + 1];

    /* Gather */
    float lp[6] = {pos[3*a], pos[3*a+1], pos[3*a+2],
                   pos[3*b], pos[3*b+1], pos[3*b+2]};
    float lg[6] = {0, 0, 0, 0, 0, 0};

    /* Enzyme reverse-mode AD */
    __enzyme_autodiff((void*)edge_energy_elem, enzyme_dup, lp, lg);

    /* Scatter with atomicAdd (multiple edges share vertices) */
    atomicAdd(&grad[3*a],   lg[0]);
    atomicAdd(&grad[3*a+1], lg[1]);
    atomicAdd(&grad[3*a+2], lg[2]);
    atomicAdd(&grad[3*b],   lg[3]);
    atomicAdd(&grad[3*b+1], lg[4]);
    atomicAdd(&grad[3*b+2], lg[5]);
}

__global__ void grad_area_kernel(const float *pos, float *grad,
                                 const int *tris, int n_faces)
{
    int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= n_faces) return;

    int a = tris[3*f], b = tris[3*f + 1], c = tris[3*f + 2];

    float lp[9] = {pos[3*a], pos[3*a+1], pos[3*a+2],
                   pos[3*b], pos[3*b+1], pos[3*b+2],
                   pos[3*c], pos[3*c+1], pos[3*c+2]};
    float lg[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};

    __enzyme_autodiff((void*)area_energy_elem, enzyme_dup, lp, lg);

    atomicAdd(&grad[3*a],   lg[0]);
    atomicAdd(&grad[3*a+1], lg[1]);
    atomicAdd(&grad[3*a+2], lg[2]);
    atomicAdd(&grad[3*b],   lg[3]);
    atomicAdd(&grad[3*b+1], lg[4]);
    atomicAdd(&grad[3*b+2], lg[5]);
    atomicAdd(&grad[3*c],   lg[6]);
    atomicAdd(&grad[3*c+1], lg[7]);
    atomicAdd(&grad[3*c+2], lg[8]);
}

/* =========================================================================
 * Kernels: energy computation (for logging — simple atomicAdd reduction)
 * ========================================================================= */

__global__ void energy_edge_kernel(const float *pos, const int *edges,
                                   int n_edges, float *out)
{
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n_edges) return;

    int a = edges[2*e], b = edges[2*e + 1];
    float lp[6] = {pos[3*a], pos[3*a+1], pos[3*a+2],
                   pos[3*b], pos[3*b+1], pos[3*b+2]};
    atomicAdd(out, edge_energy_elem(lp));
}

__global__ void energy_area_kernel(const float *pos, const int *tris,
                                   int n_faces, float *out)
{
    int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= n_faces) return;

    int a = tris[3*f], b = tris[3*f + 1], c = tris[3*f + 2];
    float lp[9] = {pos[3*a], pos[3*a+1], pos[3*a+2],
                   pos[3*b], pos[3*b+1], pos[3*b+2],
                   pos[3*c], pos[3*c+1], pos[3*c+2]};
    atomicAdd(out, area_energy_elem(lp));
}

/* =========================================================================
 * Kernel: gradient descent step (per-vertex, boundary vertices fixed)
 * ========================================================================= */

__global__ void gd_step_kernel(float *pos, const float *grad,
                               const int *boundary, int n_verts, float lr)
{
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= n_verts || boundary[v]) return;

    pos[3*v]   -= lr * grad[3*v];
    pos[3*v+1] -= lr * grad[3*v+1];
    pos[3*v+2] -= lr * grad[3*v+2];
}

/* =========================================================================
 * Host: OBJ I/O via tinyobjloader-c  (unchanged from CPU version)
 * ========================================================================= */
using Face = std::array<int, 3>;

static void tinyobj_file_reader(void * /*ctx*/,
                                const char *filename,
                                int         /*is_mtl*/,
                                const char * /*obj_filename*/,
                                char      **buf,
                                size_t     *len)
{
    FILE *f = fopen(filename, "rb");
    if (!f) { *buf = nullptr; *len = 0; return; }
    fseek(f, 0, SEEK_END);
    *len = (size_t)ftell(f);
    rewind(f);
    *buf = (char *)malloc(*len);
    fread(*buf, 1, *len, f);
    fclose(f);
}

bool load_obj(const std::string   &path,
              std::vector<float> &pos,
              std::vector<Face>   &faces)
{
    tinyobj_attrib_t   attrib;
    tinyobj_shape_t   *shapes    = nullptr;
    size_t             num_shapes = 0;
    tinyobj_material_t *mats     = nullptr;
    size_t             num_mats  = 0;

    tinyobj_attrib_init(&attrib);
    int ret = tinyobj_parse_obj(&attrib, &shapes, &num_shapes,
                                &mats, &num_mats,
                                path.c_str(), tinyobj_file_reader, nullptr,
                                TINYOBJ_FLAG_TRIANGULATE);
    if (ret != TINYOBJ_SUCCESS) {
        std::cerr << "tinyobj failed to load: " << path << "\n";
        return false;
    }

    pos.resize(attrib.num_vertices * 3);
    for (size_t i = 0; i < attrib.num_vertices * 3; ++i)
        pos[i] = attrib.vertices[i];

    int fi = 0;
    for (size_t f = 0; f < attrib.num_face_num_verts; ++f) {
        int nv = attrib.face_num_verts[f];
        if (nv == 3)
            faces.push_back({attrib.faces[fi].v_idx,
                             attrib.faces[fi+1].v_idx,
                             attrib.faces[fi+2].v_idx});
        fi += nv;
    }

    tinyobj_attrib_free(&attrib);
    tinyobj_shapes_free(shapes, num_shapes);
    tinyobj_materials_free(mats, num_mats);

    return !pos.empty();
}

void save_obj(const std::string      &path,
              const float           *pos,
              int                     n_verts,
              const std::vector<Face> &faces)
{
    std::ofstream f(path);
    for (int v = 0; v < n_verts; ++v)
        f << "v " << pos[3*v] << " " << pos[3*v+1] << " " << pos[3*v+2] << "\n";
    for (const auto &fc : faces)
        f << "f " << fc[0]+1 << " " << fc[1]+1 << " " << fc[2]+1 << "\n";
}

/* =========================================================================
 * Host: build edge list, face list, and detect boundary vertices
 * ========================================================================= */
void build_topology(int                     n_verts,
                    const std::vector<Face> &faces,
                    std::vector<int>        &out_edges,
                    std::vector<int>        &out_tris,
                    std::vector<int>        &out_boundary)
{
    std::map<std::pair<int,int>, int> edge_faces;

    for (const auto &fc : faces) {
        out_tris.push_back(fc[0]);
        out_tris.push_back(fc[1]);
        out_tris.push_back(fc[2]);
        for (int i = 0; i < 3; ++i) {
            int a = fc[i], b = fc[(i + 1) % 3];
            if (a > b) std::swap(a, b);
            edge_faces[{a, b}]++;
        }
    }

    out_boundary.assign(n_verts, 0);
    for (const auto &[e, cnt] : edge_faces) {
        out_edges.push_back(e.first);
        out_edges.push_back(e.second);
        if (cnt == 1) {
            out_boundary[e.first]  = 1;
            out_boundary[e.second] = 1;
        }
    }
}

/* =========================================================================
 * Host: generate a W x H regular grid with a sin x sin z-bump
 * ========================================================================= */
void make_grid(int W, int H,
               std::vector<float> &pos,
               std::vector<Face>   &faces)
{
    auto vid = [W](int r, int c) { return r * W + c; };

    pos.resize(W * H * 3);
    for (int r = 0; r < H; ++r) {
        for (int c = 0; c < W; ++c) {
            int    v  = vid(r, c);
            float xf = c / float(W - 1);
            float yf = r / float(H - 1);
            bool   bnd = (r == 0 || r == H-1 || c == 0 || c == W-1);
            pos[3*v]   = xf;
            pos[3*v+1] = yf;
            pos[3*v+2] = bnd ? 0.0 : std::sin(xf * M_PI) * std::sin(yf * M_PI);
        }
    }

    for (int r = 0; r + 1 < H; ++r) {
        for (int c = 0; c + 1 < W; ++c) {
            int a = vid(r, c), b = vid(r, c+1);
            int d = vid(r+1, c), e2 = vid(r+1, c+1);
            faces.push_back({a, b, e2});
            faces.push_back({a, e2, d});
        }
    }
}

/* =========================================================================
 * Main
 * ========================================================================= */
int main(int argc, char **argv)
{
    std::string input_path;
    std::string output_path;
    int    n_iter     = 200;
    float  lr         = 0.05f;
    int    save_every = 5;
    bool   use_area   = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if      ((a == "--input"      || a == "-i") && i + 1 < argc) input_path  = argv[++i];
        else if ((a == "--output"     || a == "-o") && i + 1 < argc) output_path = argv[++i];
        else if ((a == "--iter"       || a == "-n") && i + 1 < argc) n_iter      = std::stoi(argv[++i]);
        else if ((a == "--lr")                      && i + 1 < argc) lr          = std::stof(argv[++i]);
        else if ((a == "--save-every" || a == "-s") && i + 1 < argc) save_every  = std::stoi(argv[++i]);
        else if  (a == "--area")                                      use_area    = true;
        else { std::cerr << "Unknown argument: " << a << "\n"; return 1; }
    }

    /* ------------------------------------------------------------------
     * Load or generate mesh (host)
     * ------------------------------------------------------------------ */
    std::vector<float> h_pos;
    std::vector<Face>   faces;

    if (!input_path.empty()) {
        if (!load_obj(input_path, h_pos, faces)) return 1;
        std::cout << "Loaded: " << input_path << "\n";
    } else {
        make_grid(10, 10, h_pos, faces);
        std::cout << "No input given — using 10x10 generated grid\n";
    }

    int n_verts = static_cast<int>(h_pos.size() / 3);

    /* ------------------------------------------------------------------
     * Build topology (host)
     * ------------------------------------------------------------------ */
    std::vector<int> edges_vec, tris_vec, boundary_vec;
    build_topology(n_verts, faces, edges_vec, tris_vec, boundary_vec);

    int n_edges = static_cast<int>(edges_vec.size() / 2);
    int n_faces = static_cast<int>(tris_vec.size() / 3);

    int n_interior = 0;
    for (int v = 0; v < n_verts; ++v) n_interior += (boundary_vec[v] == 0);

    std::cout << "Vertices: " << n_verts
              << "  (boundary: " << n_verts - n_interior
              << ", interior: " << n_interior << ")\n"
              << "Edges: " << n_edges << "\n"
              << "Faces: " << n_faces << "\n"
              << "Mode: " << (use_area ? "area" : "edge") << "\n"
              << "Iterations: " << n_iter << "  lr: " << lr << "\n\n";

    /* ------------------------------------------------------------------
     * Allocate device memory and copy topology + initial positions
     * ------------------------------------------------------------------ */
    float *d_pos, *d_grad, *d_energy;
    int   *d_edges, *d_tris, *d_boundary;

    size_t pos_bytes  = n_verts * 3 * sizeof(float);
    size_t edge_bytes = n_edges * 2 * sizeof(int);
    size_t tri_bytes  = n_faces * 3 * sizeof(int);
    size_t bnd_bytes  = n_verts     * sizeof(int);

    CUDA_CHECK(cudaMalloc(&d_pos,      pos_bytes));
    CUDA_CHECK(cudaMalloc(&d_grad,     pos_bytes));
    CUDA_CHECK(cudaMalloc(&d_energy,   sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_edges,    edge_bytes));
    CUDA_CHECK(cudaMalloc(&d_tris,     tri_bytes));
    CUDA_CHECK(cudaMalloc(&d_boundary, bnd_bytes));

    /* Copy topology (constant for the entire run) */
    CUDA_CHECK(cudaMemcpy(d_edges,    edges_vec.data(),    edge_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tris,     tris_vec.data(),     tri_bytes,  cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_boundary, boundary_vec.data(), bnd_bytes,  cudaMemcpyHostToDevice));

    /* Copy initial vertex positions */
    CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), pos_bytes, cudaMemcpyHostToDevice));

    /* Kernel launch dimensions */
    int blocks_edges = (n_edges + BLOCK_SIZE - 1) / BLOCK_SIZE;
    int blocks_faces = (n_faces + BLOCK_SIZE - 1) / BLOCK_SIZE;
    int blocks_verts = (n_verts + BLOCK_SIZE - 1) / BLOCK_SIZE;

    /* ------------------------------------------------------------------
     * Gradient descent loop on GPU
     * ------------------------------------------------------------------ */
    printf("%-6s  %-14s  %s\n", "iter", "energy", "saved");
    printf("------  --------------  -----\n");

    int n_saved = 0;
    for (int iter = 0; iter <= n_iter; ++iter) {

        /* Save every `save_every` iterations (requires D→H copy) */
        bool do_save = !output_path.empty() && (iter % save_every == 0);
        bool do_log  = (iter % (n_iter / 10 + 1) == 0) || (iter == n_iter);

        if (do_save) {
            CUDA_CHECK(cudaMemcpy(h_pos.data(), d_pos, pos_bytes, cudaMemcpyDeviceToHost));
            char suffix[32];
            snprintf(suffix, sizeof(suffix), "_%04d.obj", iter);
            save_obj(output_path + suffix, h_pos.data(), n_verts, faces);
            ++n_saved;
        }

        if (do_log) {
            /* Compute energy on GPU */
            CUDA_CHECK(cudaMemset(d_energy, 0, sizeof(float)));
            if (use_area)
                energy_area_kernel<<<blocks_faces, BLOCK_SIZE>>>(d_pos, d_tris, n_faces, d_energy);
            else
                energy_edge_kernel<<<blocks_edges, BLOCK_SIZE>>>(d_pos, d_edges, n_edges, d_energy);

            float E;
            CUDA_CHECK(cudaMemcpy(&E, d_energy, sizeof(float), cudaMemcpyDeviceToHost));

            if (do_save) {
                char suffix[32];
                snprintf(suffix, sizeof(suffix), "_%04d.obj", iter);
                printf("%4d    %-14.6f  %s%s\n", iter, E, output_path.c_str(), suffix);
            } else {
                printf("%4d    %.6f\n", iter, E);
            }
        }

        /* Zero gradient buffer */
        CUDA_CHECK(cudaMemset(d_grad, 0, pos_bytes));

        /* Compute gradient via Enzyme on GPU */
        if (use_area)
            grad_area_kernel<<<blocks_faces, BLOCK_SIZE>>>(d_pos, d_grad, d_tris, n_faces);
        else
            grad_edge_kernel<<<blocks_edges, BLOCK_SIZE>>>(d_pos, d_grad, d_edges, n_edges);

        /* Gradient descent step (boundary vertices held fixed) */
        gd_step_kernel<<<blocks_verts, BLOCK_SIZE>>>(d_pos, d_grad, d_boundary, n_verts, lr);
    }

    CUDA_CHECK(cudaDeviceSynchronize());

    if (n_saved > 0)
        std::cout << "\nSaved " << n_saved << " meshes as "
                  << output_path << "_XXXX.obj\n";

    /* ------------------------------------------------------------------
     * Cleanup
     * ------------------------------------------------------------------ */
    cudaFree(d_pos);
    cudaFree(d_grad);
    cudaFree(d_energy);
    cudaFree(d_edges);
    cudaFree(d_tris);
    cudaFree(d_boundary);

    return 0;
}
