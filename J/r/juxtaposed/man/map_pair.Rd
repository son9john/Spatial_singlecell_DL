\name{map_pair}
\alias{map_pair}
\title{Compare two aligned spatial expression maps}
\description{Descriptive scores and local evidence for a pair of features.}
\usage{map_pair(x, y, graph, scale = 1L)}
\arguments{
\item{x, y}{Finite nonconstant numeric vectors in the same spot order.}
\item{graph}{Symmetric adjacency matrix in spot order.}
\item{scale}{Nonnegative integer heat steps for boundary J and local evidence.}
}
\value{List with boundary_j (positive for opposing changes), regional_j (steps 1, 2, 4, 8, 16), edges and signed_evidence. The last is mean incident edge evidence per spot, unbounded and missing at isolates.}
\examples{
g <- visium_graph(rep(0, 5), seq(0, 8, 2))
map_pair(1:5, 5:1, g)$boundary_j
}
