import argparse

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

		triangle_area = np.linalg.norm(np.cross(edge_ij, edge_ik)) / 2.0

		# Calculate squared edge lengths
		length_ij = np.dot(edge_ij, edge_ij)
		length_ik = np.dot(edge_ik, edge_ik)
		length_jk = np.dot(edge_jk, edge_jk)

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

			voronoi_areas[face[0]] += (
					length_ij * cot_k + length_ik * cot_j
					) / 8.0

			voronoi_areas[face[1]] += (
					length_ij * cot_k + length_jk * cot_i
					) / 8.0

			voronoi_areas[face[2]] += (
					length_ik * cot_j + length_jk * cot_i
					) / 8.0

	return voronoi_areas


# Computes inner product to calcualte the coefficients for linear combinations
# of eigenvector elements that represents coordinate signal
def compute_combination(eigenvectors):
	if uniform_laplacian:
		return eigenvectors.T @ mesh.vertex

	else:
		D = np.diag(calculate_voronoi_areas())
		return eigenvectors.T @ np.linalg.solve(D, mesh.vertex)


# For any eigenvalue that is outside of the range [freq_min, freq_max], filters
# out the eigenvalue by zeroing the corresponding coefficient
def filter_frequencies(coefficients, eigenvalues, freq_min, freq_max):
	for i in range(len(eigenvalues)):
		if eigenvalues[i] > freq_max or eigenvalues[i] < freq_min:
			coefficients[i] = 0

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
		help="Laplacian type (default: uniform)"
	)

	parser.add_argument(
		"--frequency-min",
		type=float,
		default=0.0,
		help="Minimum frequency to retain (default: 0.0)"
	)

	parser.add_argument(
		"--frequency-max",
		type=float,
		required=True,
		help="Maximum frequency to retain"
	)

	parser.add_argument(
		"--amp-range-min",
		type=float,
		default=0.0,
		help="Minimum frequency for amplification (default: 0.0)"
	)

	parser.add_argument(
		"--amp-range-max",
		type=float,
		default=float("inf"),
		help="Maximum frequency for amplification (default: no upper limit)"
	)

	parser.add_argument(
		"--amplification",
		type=float,
		default=1.0,
		help="Coefficient amplification factor (default: 1.0)"
	)

	args = parser.parse_args()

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
	coefficients = filter_frequencies(coefficients, eigenvalues,
								   args.frequency_min, args.frequency_max)

	print(coefficients)


if __name__ == "__main__":
	main()
