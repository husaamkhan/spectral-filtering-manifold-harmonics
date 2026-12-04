import argparse
import os

import geomproc
import numpy as np

uniform_laplacian = True
mesh = None


def calculate_voronoi_areas():
    voronoi_areas = np.zeros(len(mesh.vertex))

    for face in mesh.face:
        vertices = mesh.vertex[face]

        edge_ij = vertices[1] - vertices[0]
        edge_ik = vertices[2] - vertices[0]
        edge_jk = vertices[2] - vertices[1]

        # Calculate squared edge lengths
        length_ij = np.dot(edge_ij, edge_ij)
        length_ik = np.dot(edge_ik, edge_ik)
        length_jk = np.dot(edge_jk, edge_jk)

        triangle_area = np.linalg.norm(np.cross(edge_ij, edge_ik)) / 2.0

        # Calculate the angles using the dot product
        cos_i = np.dot(edge_ij, edge_ik) / np.sqrt(length_ij * length_ik)
        cos_j = np.dot(-edge_ij, edge_jk) / np.sqrt(length_ij * length_jk)
        cos_k = np.dot(-edge_ik, -edge_jk) / np.sqrt(length_ik * length_jk)

        angles = np.arccos(np.clip([cos_i, cos_j, cos_k], -1.0, 1.0))

        if np.max(angles) >= np.pi / 2.0:
            obtuse_index = np.argmax(angles)

            for i, vertex_index in enumerate(face):
                if i == obtuse_index:
                    voronoi_areas[vertex_index] += triangle_area / 2.0
                else:
                    voronoi_areas[vertex_index] += triangle_area / 4.0

        else:
            cot_i = cos_i / np.sin(angles[0])
            cot_j = cos_j / np.sin(angles[1])
            cot_k = cos_k / np.sin(angles[2])

            voronoi_areas[face[0]] += (length_ij * cot_k + length_ik * cot_j) / 8.0

            voronoi_areas[face[1]] += (length_ij * cot_k + length_jk * cot_i) / 8.0

            voronoi_areas[face[2]] += (length_ik * cot_j + length_jk * cot_i) / 8.0

    return voronoi_areas


# Computes inner product to calculate the coefficients for linear
# combinations of eigenvector elements that represent coordinate signal
def compute_combination(eigenvectors):
    # Combination coefficients are calculated with inner product if they are
    # orthonormal.

    # Eigenvector orthonormality is not guaranteed, which results in
    # poor reconstruction. If eigenvectors are not orthogonal, then there may be
    # overlapping contributions to coefficients for eigenvectors that are in
    # similar directions. If they are not unit vectors, then the coefficients
    # will be scaled by the squared magnitude of the vector.

    # If eigenvectors are not orthonormal, solves the system Gc = b, where G is
    # Gram matrix, c is the coefficients, and b is the inner product
    if uniform_laplacian:
        gram_matrix = eigenvectors.conj().T @ eigenvectors
        inner_product = eigenvectors.conj().T @ mesh.vertex

    else:
        D = np.diag(1.0 / (2.0 * calculate_voronoi_areas()))
        gram_matrix = eigenvectors.conj().T @ D @ eigenvectors
        inner_product = eigenvectors.conj().T @ D @ mesh.vertex

    # Orthonormality check
    if np.allclose(
        gram_matrix, np.eye(len(eigenvectors))
    ):
        return inner_product

    else:
        return np.linalg.solve(gram_matrix, inner_product)


# For any eigenvalue that is outside of the range [freq_min, freq_max], filters
# out the eigenvalue by zeroing the corresponding coefficient
def filter_frequencies(coefficients, eigenvalues, freq_min, freq_max):
    for i in range(len(eigenvalues)):
        if (freq_max != None and np.abs(eigenvalues[i]) > freq_max) or (
            freq_min != None and np.abs(eigenvalues[i]) < freq_min
        ):
            coefficients[i] = 0

    return coefficients


def amplify_frequencies(
    coefficients, eigenvalues, amplification, amp_range_min, amp_range_max
):
    for i in range(len(eigenvalues)):
        if (amp_range_max == None or np.abs(eigenvalues[i]) <= amp_range_max) and (
            amp_range_min == None or np.abs(eigenvalues[i]) >= amp_range_min
        ):
            coefficients[i] *= amplification

    return coefficients


def main():
    global mesh
    global uniform_laplacian

    parser = argparse.ArgumentParser(description="Manifold harmonics mesh processing")

    parser.add_argument("mesh", help="Path to the input mesh")

    parser.add_argument(
        "--laplacian",
        choices=["uniform", "geometric"],
        default="uniform",
        help="Laplacian type (default: uniform)",
    )

    parser.add_argument(
        "--filter",
        action="store_true",
        help="Filter frequencies",
    )

    parser.add_argument(
        "--amplify",
        type=float,
        metavar="FACTOR",
        help="Amplify coefficients by the specified factor",
    )
    parser.add_argument(
        "--filter-range-min",
        type=float,
        default=None,
        help="Minimum frequency to retain when filtering",
    )

    parser.add_argument(
        "--filter-range-max",
        type=float,
        default=None,
        help="Maximum frequency to retain when filtering",
    )

    parser.add_argument(
        "--amp-range-min",
        type=float,
        default=None,
        help="Minimum frequency for amplification",
    )

    parser.add_argument(
        "--amp-range-max",
        type=float,
        default=None,
        help="Maximum frequency for amplification",
    )

    args = parser.parse_args()

    if not args.filter and args.amplify == None:
        parser.error("Either --filter or --amplify must be specified")

    if args.filter and (
        args.filter_range_min == None and args.filter_range_max == None
    ):
        parser.error(
            "--filter requires at least one of --filter-range-min or --filter-range-max"
        )

    mesh = geomproc.load(args.mesh)
    mesh.normalize()

    mesh.compute_connectivity()

    # Set Laplacian-Beltrami operator based on input
    if args.laplacian == "geometric":
        uniform_laplacian = False
        laplacian, _, _ = mesh.geometric_laplacian()

    else:
        laplacian = mesh.uniform_laplacian()

    eigenvalues, eigenvectors = np.linalg.eig(laplacian)

    coefficients = compute_combination(eigenvectors)

    if args.filter:
        if args.filter_range_min != None:
            np.abs(args.filter_range_min)

        if args.filter_range_max != None:
            (np.abs(args.filter_range_max),)

        coefficients = filter_frequencies(
            coefficients,
            eigenvalues,
            args.filter_range_min,
            args.filter_range_max,
        )

    elif args.amplify != None:
        if args.amp_range_min != None:
            np.abs(args.amp_range_min)

        if args.amp_range_max != None:
            (np.abs(args.amp_range_max),)

        coefficients = amplify_frequencies(
            coefficients,
            eigenvalues,
            args.amplify,
            args.amp_range_min,
            args.amp_range_max,
        )

    # New vertices can be found by computing the result of the combination with
    # the filtered and amplified coefficients
    # NOTE: Convert the reconstructed vertices to real values. np.linalg.eig()
    # returns complex128 eigenvectors even when their imaginary components
    # are zero (in this case, they are zero). GeomProc's
    # compute_vertex_and_face_normals() expects real coordinates and cannot cast
    # complex128 values to float64.
    mesh.vertex = np.real(eigenvectors @ coefficients)
    mesh.compute_vertex_and_face_normals()

    output_path = os.path.join("output", f"reconstructed_{os.path.basename(args.mesh)}")
    os.makedirs("output", exist_ok=True)

    mesh.save(output_path)

    print(f"Reconstructed mesh saved at {output_path}")


if __name__ == "__main__":
    main()
