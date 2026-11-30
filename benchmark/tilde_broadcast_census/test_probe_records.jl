# Lightweight evidence checks: Base + Test only, no RKPPL builds or AD.
# julia --startup-file=no benchmark/tilde_broadcast_census/test_probe_records.jl
using Test
include(joinpath(@__DIR__, "probe_records.jl"))

@testset "census distinguishes execution failures from refusals" begin
    log = """
    ### A01 | x[1:3] .~ Normal.(0, 1)
        LOWERED (validated; no kernel built)
    ### A02 | x[1:3] .~ Normal(0, 1)
        ACCEPTED at lowering, FAILED at build/evaluation DomainError: negative power
    ### A03 | x[1:3] .~ Normal.(m, 1)
        REFUSED (lowering) SurfaceLoweringError: example
    ### A04 | x[1:3] .~ Normal.(m, 1)
        LOWERED, REFUSED (validation) ArgumentError: shape mismatch
    ### A05 | x[1:3] .~ Normal.(m, 1)
    ### A06 | x[1:3] .~ Normal.(m, 1)
        ACCEPTED coords=3 names=[:x]
        VALUES A06 (x = [0.1, 0.2, 0.3],)
        prior=-3.0 likelihood=-2.0 total=-5.0
    """
    records = read_probe(IOBuffer(log))
    @test length(records) == 6
    for js in ("VALID", "ERROR")
        @test comparison(records["A01"], js, -5.0) == "DENSITY NOT RUN"
        @test comparison(records["A02"], js, -5.0) == "BUILD/EVALUATION FAILED"
        @test comparison(records["A05"], js, -5.0) == "INCOMPLETE PROBE"
    end
    @test comparison(records["A03"], "ERROR", NaN) == "both refuse"
    @test comparison(records["A04"], "ERROR", NaN) == "both refuse"
    @test comparison(records["A03"], "VALID", -5.0) == "RKPPL REFUSES VALID JULIA"
    complete = records["A06"]
    @test comparison(complete, "VALID", -5.0) == "agree"
    @test comparison(complete, "VALID", -6.0) == "DIFFERENT VALUE"
    @test comparison(complete, "ERROR", NaN) == "RKPPL ACCEPTS WHAT JULIA REJECTS"
    @test comparison(complete, "REFERENCE FAILED", NaN) == "REFERENCE FAILED"
    @test comparison(complete, "n/a", NaN) == "NO JULIA REFERENCE"
    for field in (:values, :prior, :likelihood, :total)
        partial = copy(complete)
        delete!(partial, field)
        @test comparison(partial, "VALID", -5.0) == "INCOMPLETE PROBE"
    end
    @test comparison(Dict(:status => "not run"), "VALID", -5.0) == "NOT RUN"
    @test_throws ErrorException read_probe(IOBuffer(log * log))
    @test_throws ErrorException read_probe(IOBuffer(replace(log, "VALUES A06" => "VALUES A05")))
    @test_throws SystemError read_probe(joinpath(@__DIR__, "no-such-census-output.log"))
    @test comparison_passed("agree")
    @test comparison_passed("both refuse")
    @test parse_probe_values(complete[:values], @__MODULE__) == (x = [0.1, 0.2, 0.3],)
    @test_throws UndefVarError parse_probe_values("no_such_census_values", @__MODULE__)
    @test_throws ErrorException parse_probe_values("[1, 2, 3]", @__MODULE__)
    @test_throws Exception parse_probe_values("(x =", @__MODULE__)
    @test tsvrow(("P01", "first\nsecond\tthird", "ERROR")) == "P01\tfirst second third\tERROR"
    for verdict in ("DIFFERENT VALUE", "NOT RUN", "REFERENCE FAILED", "INCOMPLETE PROBE",
            "DENSITY NOT RUN", "BUILD/EVALUATION FAILED", "NO JULIA REFERENCE")
        @test !comparison_passed(verdict)
    end
end

@testset "focused checks select exact case ids" begin
    cases = [(("A01",), (;)), (("A01b",), (;)), (("P01",), (;))]
    @test selected_case_ids(cases, "") == Set(["A01", "A01b", "P01"])
    @test selected_case_ids(cases, "A01") == Set(["A01"])
    @test selected_case_ids(cases, "P01,A01") == Set(["A01", "P01"])
    @test_throws ErrorException selected_case_ids(cases, "A010")
end

@testset "stored census has no density evidence" begin
    records = read_probe(joinpath(@__DIR__, "rkppl_lowering.log"))
    @test length(records) == 212
    @test count(p -> p[:status] == "LOWERED ONLY", values(records)) == 116
    @test count(p -> p[:status] == "REFUSED", values(records)) == 96
    @test !any(p -> haskey(p, :total), values(records))
    @test all(id -> records[id][:status] == "LOWERED ONLY", ("P01", "P02", "P03", "P04"))
end
