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

@testset "a dotted operator is shown the way it is written" begin
    # `@.` writes `a + b` as `(+).(a, b)`, and that is what a kernel records.
    shown(source) = RK._locality_source(source_recipe(source))
    @test shown(:((+).(exp.(xs), x))) == "exp.(xs) .+ x"
    @test shown(:((-).((*).(a, b), c))) == "a .* b .- c"
    @test shown(:((/).((-).(a, b), (^).(b, c)))) == "(a .- b) ./ b .^ c"
    @test shown(:((<).(a, b))) == "a .< b"
    @test shown(:(g((-).(a, b)) + 1)) == "g(a .- b) + 1"
    # More than two operands are nested from the left, as Julia reads them.
    @test shown(:((+).(a, (*).(b, x), c))) == "(a .+ b .* x) .+ c"
    # These keep the call form: one operand, a splat, a keyword, an operator
    # without a dotted spelling, and a call that is no operator. A dot in front
    # of `..` would spell `...`.
    for kept in (:((-).(x)), :((+).(a...)), :((+).(a, b...)), :((+).(a, b; k = 1)),
                 :((≈).(a, b; atol = 1)), :((:).(a, b)), :((..).(a, b)),
                 :(f.(a, b)), :(a.b))
        @test shown(kept) == string(kept)
    end
    # Below another macro's call and in quoted code the two spellings can mean
    # different things, so the record is shown as it is: `@fastmath (+).(a, b)`
    # runs `add_fast.(a, b)`, and `@fastmath a .+ b` runs the plain sum.
    @test shown(:(@fastmath (+).(a, b))) == "@fastmath (+).(a, b)"
    @test shown(:(y = @fastmath((+).(a, (-).(b, c))))) == "y = @fastmath((+).(a, (-).(b, c)))"
    @test shown(Expr(:call, :f, Expr(:quote, :((+).(a, b))), :((-).(a, b)))) ==
          "f(:((+).(a, b)), a .- b)"
    # The shown form computes what the recorded form computes.
    for source in (:((+).(exp.([1.0, 2.0]), 0.5)),
                   :((+).([1.0, 2.0], (*).([3.0, 5.0], 0.5), 2.0)),
                   :((/).((-).([1.0, 2.0], [3.0, 5.0]), (^).([3.0, 5.0], 2))))
        @test Core.eval(@__MODULE__, Meta.parse(shown(source))) == Core.eval(@__MODULE__, source)
    end
end

end # module
