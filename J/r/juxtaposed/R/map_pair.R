map_pair <- function(x, y, graph, scale = 1L) {
  valid <- function(v) is.numeric(v) && is.null(dim(v)) && length(v) >= 2L &&
    all(is.finite(v)) && diff(range(v)) > 0
  if (!valid(x) || !valid(y) || length(x) != length(y))
    stop("expected finite nonconstant vectors of equal length")
  if (!is.numeric(scale) || length(scale) != 1L || !is.finite(scale) ||
      scale < 0 || scale != floor(scale)) stop("scale must be a nonnegative integer")
  values <- cbind(x,y)
  edges <- score_edges(values, graph, scale = scale)
  list(boundary_j = juxtaposition_score(x, y, graph, scale = scale),
       regional_j = regional_juxtaposition_matrix(values, graph)[1,2],
       signed_evidence = edges_to_nodes(edges, length(x), "signed_evidence"), edges = edges)
}
