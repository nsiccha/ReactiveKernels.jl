module LocalitySourceDisplayTests

using ReactiveKernels, Test
const RK = ReactiveKernels

source_recipe(source) = RK.Recipe(1, (), (), identity, 1.0, nothing, false, source)

@testset "locality source display preserves nested do expressions" begin
    # The inner lambda has one value after its line-number node. Removing
    # source locations must still leave a valid body for Julia's printer.
    source = quote
        map(1:3) do a
            map(1:2) do j
                a
            end
        end
    end
    original = deepcopy(source)
    displayed = RK._locality_source(source_recipe(source))
    @test isequal(source, original)
    expected = [[1, 1], [2, 2], [3, 3]]
    authored_value = Core.eval(@__MODULE__, deepcopy(original))
    @test authored_value == expected
    @test Core.eval(@__MODULE__, Meta.parse(displayed)) == authored_value
end

@testset "locality source display retains ordinary sources and fallback names" begin
    source = :(sum(abs2, [2, 3]))
    original = deepcopy(source)
    displayed = RK._locality_source(source_recipe(source))
    @test isequal(source, original)
    @test Core.eval(@__MODULE__, Meta.parse(displayed)) == 13

    # A named source remains readable when no expression is available.
    named = RK._locality_source(source_recipe(:abs))
    @test Core.eval(@__MODULE__, Meta.parse(named)) === abs
    # A recipe without authored source falls back to its actual operation.
    fallback = RK.Recipe(2, (), (), abs, 1.0, nothing, false)
    name = RK._locality_source(fallback)
    @test Core.eval(@__MODULE__, Meta.parse(name)) === abs
end

@testset "a macro call is shown without its place" begin
    source = :(@. abs2([2, 3]) + 1)
    @test occursin("#=", string(source))
    displayed = RK._locality_source(source_recipe(source))
    @test !occursin("#=", displayed)
    @test Core.eval(@__MODULE__, Meta.parse(displayed)) == [5, 10]
end

end # module
