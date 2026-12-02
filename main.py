import argparse
import numpy
import geomproc


def main():
	parser = argparse.ArgumentParser(description="Manifold harmonics mesh processing")

	parser.add_argument("mesh", help="Path to the input mesh")

	parser.add_argument(
		"--laplacian",
		choices=["uniform", "geometric"],
		default="uniform",
		help="Laplacian type (default: uniform)"
	)

	args = parser.parse_args()

	mesh = geomproc.load(args.mesh)
	mesh.normalize()

	mesh.compute_connectivity()

	# Set Laplacian-Beltrami operator based on input
	if args.laplacian == "geometric":
		laplacian, _, _ = mesh.geometric_laplacian()

	else:
		laplacian = mesh.uniform_laplacian()

	eigenvalues, eigenvectors = numpy.linalg.eig(laplacian)


if __name__ == "__main__":
	main()
