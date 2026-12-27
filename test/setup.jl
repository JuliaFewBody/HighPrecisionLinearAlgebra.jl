# Names and settings that the test files share
using Test
using HighPrecisionLinearAlgebra
using LinearAlgebra
using MultiFloats
using Random
using Serialization
using GenericLinearAlgebra

const HP = HighPrecisionLinearAlgebra
Random.seed!(1)
fro(X) = sqrt(sum(x -> Float64(x)^2, X))
