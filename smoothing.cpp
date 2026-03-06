/*
 * Mesh smoothing via Enzyme autodiff (C++)
 * Mirrors the two modes of RXMesh apps/Smoothing/smoothing.cu
 *
 * Edge mode (default):
 *   E(V) = sum_{(i,j) in edges} || v_i - v_j ||^2
 *   → drives interior vertices toward the average of their neighbours
 *     (discrete Laplace equation with fixed boundary)
 *
 * Area mode (--area):
 *   E(V) = sum_{(a,b,c) in faces} 0.5 * || (x_b-x_a) x (x_c-x_a) ||
 *   → minimises total surface area with fixed boundary (discrete minimal surface)
 *
 * Enzyme differentiates both energies automatically.
 *
 * Usage:
 *   ./smoothing [--input mesh.obj] [--output prefix] [--iter 200]
 *               [--lr 0.05] [--save-every 5] [--area]
 *
 * If --input is omitted a 10x10 grid with a sin bump is used.
 */

/* Declare Enzyme's interface directly — avoids pulling in <enzyme/tuple>
 * which redefines the internal libc++ macro _NOEXCEPT and breaks headers. */
int enzyme_dup;
template <typename Return, typename... T>
Return __enzyme_autodiff(T...);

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

/* =========================================================================
 * Global mesh topology — treated as constants by Enzyme (not active args).
 * ========================================================================= */
static int  g_n_verts  = 0;
static int  g_n_edges  = 0;
static int *g_edges    = nullptr;   /* [2 * g_n_edges]: pairs of vertex indices */
static int  g_n_faces  = 0;
static int *g_tris     = nullptr;   /* [3 * g_n_faces]: triplets of vertex indices */
static int *g_boundary = nullptr;   /* [g_n_verts]:     1 = boundary vertex        */

/* =========================================================================
 * Energy: edge mode — sum of squared edge lengths.
 * Gradient is the discrete Laplacian operator.
 * ========================================================================= */
float energy_edge(float *pos)
{
    float E = 0.0f;
    for (int e = 0; e < g_n_edges; ++e) {
        int a = g_edges[2 * e];
        int b = g_edges[2 * e + 1];
        float dx = pos[3*a]   - pos[3*b];
        float dy = pos[3*a+1] - pos[3*b+1];
        float dz = pos[3*a+2] - pos[3*b+2];
        E += dx*dx + dy*dy + dz*dz;
    }
    return E;
}

/* =========================================================================
 * Energy: area mode — sum of triangle areas (0.5 * ||cross||).
 * Gradient drives the mesh toward a minimal surface.
 * ========================================================================= */
float energy_area(float *pos)
{
    float E = 0.0f;
    for (int f = 0; f < g_n_faces; ++f) {
        int a = g_tris[3 * f];
        int b = g_tris[3 * f + 1];
        int c = g_tris[3 * f + 2];

        float d0x = pos[3*b]   - pos[3*a],   d1x = pos[3*c]   - pos[3*a];
        float d0y = pos[3*b+1] - pos[3*a+1], d1y = pos[3*c+1] - pos[3*a+1];
        float d0z = pos[3*b+2] - pos[3*a+2], d1z = pos[3*c+2] - pos[3*a+2];

        float nx = d0y*d1z - d0z*d1y;
        float ny = d0z*d1x - d0x*d1z;
        float nz = d0x*d1y - d0y*d1x;

        E += 0.5f * sqrtf(nx*nx + ny*ny + nz*nz);
    }
    return E;
}

/* grad[k] += dE/d(pos[k])  —  must zero grad before calling */
void grad_energy_edge(float *pos, float *grad)
{
    __enzyme_autodiff<float>(energy_edge, enzyme_dup, pos, grad);
}

void grad_energy_area(float *pos, float *grad)
{
    __enzyme_autodiff<float>(energy_area, enzyme_dup, pos, grad);
}

/* =========================================================================
 * OBJ I/O via tinyobjloader-c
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

    /* vertices: float → float */
    pos.resize(attrib.num_vertices * 3);
    for (size_t i = 0; i < attrib.num_vertices * 3; ++i)
        pos[i] = attrib.vertices[i];

    /* faces: TRIANGULATE guarantees every face_num_verts[f] == 3 */
    int fi = 0;  /* index into attrib.faces[] */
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
 * Build edge list, face list, and detect boundary vertices.
 * A boundary edge belongs to exactly one face.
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
        if (cnt == 1) {                             /* boundary edge */
            out_boundary[e.first]  = 1;
            out_boundary[e.second] = 1;
        }
    }
}

/* =========================================================================
 * Fallback: generate a W×H regular grid with a sin×sin z-bump.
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
     * Load or generate mesh
     * ------------------------------------------------------------------ */
    std::vector<float> pos;
    std::vector<Face>   faces;

    if (!input_path.empty()) {
        if (!load_obj(input_path, pos, faces)) return 1;
        std::cout << "Loaded: " << input_path << "\n";
    } else {
        make_grid(10, 10, pos, faces);
        std::cout << "No input given — using 10x10 generated grid\n";
    }

    g_n_verts = static_cast<int>(pos.size() / 3);

    /* ------------------------------------------------------------------
     * Build topology
     * ------------------------------------------------------------------ */
    std::vector<int> edges_vec, tris_vec, boundary_vec;
    build_topology(g_n_verts, faces, edges_vec, tris_vec, boundary_vec);

    g_n_edges  = static_cast<int>(edges_vec.size() / 2);
    g_edges    = edges_vec.data();
    g_n_faces  = static_cast<int>(tris_vec.size() / 3);
    g_tris     = tris_vec.data();
    g_boundary = boundary_vec.data();

    int n_interior = 0;
    for (int v = 0; v < g_n_verts; ++v) n_interior += (g_boundary[v] == 0);

    std::cout << "Vertices: " << g_n_verts
              << "  (boundary: " << g_n_verts - n_interior
              << ", interior: " << n_interior << ")\n"
              << "Edges: " << g_n_edges << "\n"
              << "Faces: " << g_n_faces << "\n"
              << "Mode: " << (use_area ? "area" : "edge") << "\n"
              << "Iterations: " << n_iter << "  lr: " << lr << "\n\n";

    /* ------------------------------------------------------------------
     * Gradient descent with Enzyme-computed gradient
     * ------------------------------------------------------------------ */
    float *p    = pos.data();
    auto    grad = std::vector<float>(pos.size(), 0.0);
    float *g    = grad.data();

    printf("%-6s  %-14s  %s\n", "iter", "energy", "saved");
    printf("------  --------------  -----\n");

    int n_saved = 0;
    for (int iter = 0; iter <= n_iter; ++iter) {

        /* Save every `save_every` iterations when an output prefix is given */
        bool do_save = !output_path.empty() && (iter % save_every == 0);
        if (do_save) {
            char suffix[32];
            snprintf(suffix, sizeof(suffix), "_%04d.obj", iter);
            save_obj(output_path + suffix, p, g_n_verts, faces);
            ++n_saved;
        }

        if (iter % (n_iter / 10 + 1) == 0 || iter == n_iter) {
            float E = use_area ? energy_area(p) : energy_edge(p);
            if (do_save) {
                char suffix[32];
                snprintf(suffix, sizeof(suffix), "_%04d.obj", iter);
                printf("%4d    %-14.6f  %s%s\n",
                       iter, E, output_path.c_str(), suffix);
            } else {
                printf("%4d    %.6f\n", iter, E);
            }
        }

        /* Enzyme reverse-mode AD: accumulate dE/d(pos[k]) into grad */
        std::fill(grad.begin(), grad.end(), 0.0f);
        if (use_area) grad_energy_area(p, g);
        else          grad_energy_edge(p, g);

        /* Gradient descent step — boundary vertices held fixed */
        for (int v = 0; v < g_n_verts; ++v) {
            if (!g_boundary[v]) {
                p[3*v]   -= lr * g[3*v];
                p[3*v+1] -= lr * g[3*v+1];
                p[3*v+2] -= lr * g[3*v+2];
            }
        }
    }

    if (n_saved > 0)
        std::cout << "\nSaved " << n_saved << " meshes as "
                  << output_path << "_XXXX.obj\n";

    return 0;
}
