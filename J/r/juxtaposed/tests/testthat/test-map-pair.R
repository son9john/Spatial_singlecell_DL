test_that("two aligned vectors yield paired maps", {
  v <- 1:8
  g <- visium_graph(v * 0, 2 * v)
  z <- map_pair(v,-v,g)
  expect_equal(as.numeric(z$boundary_j),1)
  expect_true(z$regional_j < 0 && all(z$signed_evidence > 0))
  expect_error(map_pair(v,v * 0,g))
  expect_error(map_pair(v,v,g,-1))
})
