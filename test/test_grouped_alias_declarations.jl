# Enforced declarations survive aliases through plate composition and grouping.
module GroupedAliasDeclarationRegression
using ReactiveKernels, DifferentiationInterface, Test
import Enzyme
const RK=ReactiveKernels
@kernel alias_loss(x::Vector{Float64}, shift::Float64) = begin
    alias = x
    middle = plate(alias, shift) do a, b
        a + b
    end
    cells = plate(middle) do a
        a * a
    end
    loss = sum(cells)
    return loss
end
# No source declaration: exemplars must not authorize a zero-axis rewrite.
@kernel generic_collection_chain(x) = begin
    alias = x
    middle = plate(alias) do a
        [a, 2a]
    end
    cells = plate(middle) do a
        sum(a)
    end
    return cells
end
native_loss(x, shift) = sum((a -> (a + shift)^2).(x))
nodes(x::Expr) = 1 + sum(nodes, x.args; init=0)
nodes(x::RK._PlateProgram) = nodes(x.ast)
nodes(x) = 1
@testset "canonical declared aliases retain grouped cells" begin
    body=RK._fuse_authored_plate_chains(plan(alias_loss))
    @test count(r -> r.op isa RK._AuthoredPlateOp, body.recipes)==1
    kernels=Any[]
    for n in (100,400)
        x=repeat([0.1,0.5],n)
        k=prepare(alias_loss; bound=(;x))
        push!(kernels,k)
        @test any(op -> op===RK._cell_multiplicity_weighted, RK._kernel_ops(k))
        counts=only([r.op.value for r in k.lowered_recipes if
            r.op isa RK._BoundConstant && endswith(string(only(r.outputs).name),"_multiplicity")])
        @test counts==[n,n]
        @test k(0.2)≈native_loss(x,0.2)
        ad=prepare_ad(k, AutoEnzyme(;mode=Enzyme.Reverse),0.2;active=:shift)
        for shift in (0.2,-0.4)
            value,gradient=ad_value_and_gradient(ad,shift)
            expected=last(only(Enzyme.autodiff(Enzyme.Reverse,native_loss,
                Enzyme.Active,Enzyme.Const(x),Enzyme.Active(shift))))
            @test value≈native_loss(x,shift)
            @test gradient≈expected
        end
    end
    @test nodes(code_expr(first(kernels)))==nodes(code_expr(last(kernels)))
    @test prepare(alias_loss;bound=(x=Float64[],))(0.2)==0.0
    @test_throws MethodError prepare(alias_loss)(0.1,0.2)
    # Selecting the unannotated alias as HAVE still enforces the original
    # source declaration. The optimization must use that same contract.
    alias_cut=prepare(alias_loss;have=(:alias,:shift),want=:loss)
    @test alias_cut([0.1,0.5],0.2)≈native_loss([0.1,0.5],0.2)
    @test alias_cut(Float64[],0.2)==0.0
    @test_throws MethodError alias_cut(0.1,0.2)
    @test_throws MethodError alias_cut([1,2],0.2)
    bound_alias=prepare(alias_loss;have=(:alias,:shift),want=:loss,
                        bound=(alias=[0.1,0.5],))
    @test bound_alias(0.2)≈native_loss([0.1,0.5],0.2)
    @test_throws MethodError prepare(alias_loss;have=(:alias,:shift),want=:loss,
                                     bound=(alias=0.1,))
    generic=prepare(generic_collection_chain)
    for x in (2.0,[2.0,4.0],Float64[],3.0)
        middle=(a->[a,2a]).(x)
        @test generic(x)==sum.(middle)
    end
    specialized=prepare(generic_collection_chain;exemplars=([2.0],))
    @test specialized([2.0,4.0])==[6.0,12.0]
    @test_throws ArgumentError specialized(2.0)
end
end
