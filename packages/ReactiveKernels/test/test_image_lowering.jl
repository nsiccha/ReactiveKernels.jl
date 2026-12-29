using ReactiveKernels, Test

# The lowering (`_lower_with_ops_collecting`) is the largest function of the
# package, and the package image holds one compiled body for all its callers.
# Where Julia 1.10 infers a call of the lowering to itself, it also stores a
# version for the return type only, without code. Loading the image enables one
# version of a function, here the empty one, and every process compiled the
# lowering again (snag `lowering-image-n-d4bce2fb`). A fresh process loads the
# image and lists the versions a call can use, before anything calls the lowering.
@testset "the package image keeps the lowering's code" begin
    probe = raw"""
        using ReactiveKernels
        usable(method) = [code for instance in Base.specializations(method) if instance !== nothing
                          for code in versions(instance) if code.max_world == typemax(UInt)]
        function versions(instance)
            found = Core.CodeInstance[]
            isdefined(instance, :cache) || return found
            push!(found, instance.cache)
            while isdefined(last(found), :next)
                push!(found, last(found).next)
            end
            found
        end
        # Its machine code, or without native images the source to compile it from.
        keeps_code(code) = code.invoke != C_NULL || code.inferred !== nothing
        # The function that holds the body of a method with keywords.
        lowering = Base.bodyfunction(only(methods(ReactiveKernels._lower_with_ops_collecting)))
        codes = usable(only(methods(lowering)))
        println("LOWERING\t", length(codes), "\t", count(keeps_code, codes))
        """
    command = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e $probe`
    line = only(filter(startswith("LOWERING\t"), readlines(pipeline(command; stderr = stderr))))
    found, kept = parse.(Int, split(line, '\t')[2:3])
    @test found > 0
    @test kept == found
end
