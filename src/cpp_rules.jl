# C++ adapters for owned derivative rules (CONTRIBUTING.md, "Derivative
# authority"): `cpp_source` translates a `derivative_rule` call into a call of a
# generated function, and registers that function's augmented forward and
# reverse passes with static Enzyme, generated from the same activity-selected
# cuts of the rule's graph that the Enzyme.jl, ChainRules and JAX adapters use.
# No derivative is written here: the three functions are translations of the
# rule's primal cut and of its two staged reverse cuts.
#
# ABI. Static Enzyme reads `void* __enzyme_register_gradient_<x>[3] = {primal,
# augmented forward, reverse}` (its `preserve-nvvm` pass; it runs at pipeline
# start when the plugin is loaded into clang, and must be named before `enzyme`
# in an explicit `opt` pipeline). Every argument of the generated functions is a
# pointer or an integer, never a floating-point value: Enzyme passes each with
# its shadow, and a constant pointer argument gets the primal pointer itself as
# its shadow, so the reverse accumulates a cotangent only where the shadow is a
# different address. A floating-point scalar input is passed by pointer to a
# copy, and the scalar result is written through a pointer. This is the same
# shadow accumulation convention for scalar and vector inputs.
#
# Lifetimes. Enzyme gives a custom rule no protection for memory its pointer
# arguments reach, so the augmented forward returns, as Enzyme's tape, a copy of
# every residual the reverse cut reads (the rule's `stage_residuals`: inputs,
# the result or intermediates). Enzyme keeps a returned tape value in its own
# caches until the reverse, so the tape costs no allocation of the rule's own
# when it is a value: nothing when the reverse cut reads no residual, the
# residual itself when it reads one Float64 or Float32 scalar, and a struct of
# them, one field per residual, when it reads several. The reverse takes the
# value tape as its last argument, as the C ABI passes it. Static Enzyme accepts
# a struct tape from libEnzyme `d446e665` (native `dogfood` line) on; earlier
# builds stop `opt` (Enzyme snag `static-c-custom-1a9b45fd`; reproducers in
# benchmark/cpp_export/enzyme_custom_rules). Any other set of residuals, a
# vector or an integer among them, is copied into one heap block, which the
# reverse reads and frees: a vector has no fixed size. In the portable runtime
# the block comes from the call's workspace and goes back to it, as the
# call's arrays do (`rk_cpp::workspace_take`, `workspace_give`). A failed portable
# augmented forward returns a null heap tape, or a zero value tape, and its
# reverse returns at once: on the null tape, or on the caller's context
# error, which the portable runtime never clears. The reverse takes the
# result's cotangent from its shadow and zeroes the shadow. Scalar rules retain
# the partials from their joint value/partials cut; reverse contracts these
# with the output cotangent, as the native scalar-rule adapter does.
#
# Coverage. The result is one Float64 or Float32 scalar; inputs are such scalars,
# Int64/Int32/Bool scalars, or vectors of Float64/Float32/Int64/Int32. A vector
# result needs its storage to outlive the call with a shadow Enzyme knows about
# and is refused, as is a rule without a reverse branch. The reverse runs the
# cut of every differentiable input (the C ABI carries no activity), and forward
# mode is not registered: static Enzyme's forward mode differentiates the
# generated primal function as ordinary code.

# The helper definitions the emitted code calls, in order. A source body's
# function that no kept code calls is left out: a conditional's arms and a
# loop's body may be lowered more than once (`_cpp_branch_locals!`,
# `_cpp_loop!`), and a pass whose result is discarded may have defined one for
# a signature no kept call has. A definition calls only those before it, so one
# pass from the last keeps exactly the functions `roots` reach.
function _cpp_helper_text(ctx, roots...)
    definitions = ctx.helpers.definitions
    isempty(definitions) && return ""
    functions = ctx.helpers.functions
    # The called functions of a portable source that its roots (the entry's
    # lines, a gradient entry) reach; without roots, every definition.
    if !isempty(functions) && !isempty(roots)
        called = Set{String}()
        calls!(text) = foreach(m -> push!(called, m.match), eachmatch(r"\brk_\w+(?=\()", text))
        foreach(calls!, roots)
        keep = trues(length(definitions))
        for i in reverse(eachindex(definitions))
            name = get(functions, i, nothing)
            name === nothing || name in called || (keep[i] = false; continue)
            calls!(definitions[i])
        end
        definitions = definitions[keep]
    end
    "\n" * join(definitions, "\n")
end

const _CPP_RULE_SCALAR = (Float64, Float32)
const _CPP_RULE_INTEGER = (Int64, Int32, Bool)
const _CPP_RULE_ELEMENT = (Float64, Float32, Int64, Int32)

function _cpp_rule_kind(T)
    T in _CPP_RULE_SCALAR && return :float
    T in _CPP_RULE_INTEGER && return :integer
    T <: Vector && eltype(T) in _CPP_RULE_ELEMENT && return :vector
    nothing
end

_cpp_operand(ctx, x) = _cpp_value(ctx, x isa _CppValue ? x : _cpp_literal(ctx, x))

# The tape form for the residuals the reverse cut reads (see "Lifetimes").
function _cpp_rule_tape_kind(residuals)
    isempty(residuals) && return :none
    all(r -> r.T in _CPP_RULE_SCALAR, residuals) || return :heap
    length(residuals) == 1 ? :value : :struct
end

_cpp_rule_differentiable(::DerivativeRule{Name,N,Inputs,Primal,Forward,Reverse,Staged,
        PO,FO,RO,SO,LO,Result,D}) where
        {Name,N,Inputs,Primal,Forward,Reverse,Staged,PO,FO,RO,SO,LO,Result,D} = D

_cpp_rule_name(::Union{ScalarDerivativeRule{Name},DerivativeRule{Name}}) where {Name} = Name
_cpp_rule_primal_spec(::Union{ScalarDerivativeRule{Name,N,Inputs,Primal},
        DerivativeRule{Name,N,Inputs,Primal}}) where {Name,N,Inputs,Primal} = Primal
_cpp_rule_has_reverse(::ScalarDerivativeRule) = true
_cpp_rule_has_reverse(rule::DerivativeRule) = has_reverse_branch(rule)
_cpp_rule_mask(rule::DerivativeRule, types) = _cpp_rule_differentiable(rule)
_cpp_rule_mask(::ScalarDerivativeRule, types) =
    sum((T in _CPP_RULE_SCALAR ? 1 << (i - 1) : 0) for (i, T) in enumerate(types))

function _cpp_rule_stage(rule::DerivativeRule{Name,N,Inputs,Primal,Forward,Reverse,Staged},
        mask) where {Name,N,Inputs,Primal,Forward,Reverse,Staged}
    stage, back, _, _ = Staged[mask]
    stage_ops, back_ops = rule.staged_ops[mask]
    (stage, back, stage_ops, back_ops, _stage_return(Staged[mask]))
end

function _cpp_rule_stage(rule::ScalarDerivativeRule{Name,N,Inputs,Primal,Cuts},
        mask) where {Name,N,Inputs,Primal,Cuts}
    stage = Cuts[mask]
    # The graph supplies every partial. This only generates the scalar chain
    # rule contraction, using the same cut encoding as authored reverse rules.
    n = count_ones(mask)
    partials = ntuple(i -> Symbol(:rk_partial_, i), n)
    cotangents = ntuple(i -> Symbol(:rk_cotangent_, i), n)
    seed = :rk_output_cotangent
    steps = ntuple(i -> (cotangents[i], 1, (partials[i], seed)), n)
    back = ((partials..., seed), steps, cotangents)
    (stage, back, rule.cut_ops[mask], (*,), stage[3])
end

# Result slot. The calls in one C++ function write their results to one slot per
# result type, declared at the top of the function (`_cpp_with_rule_slots`), and
# each call copies its result out of the slot at once. Enzyme hands the slot's
# address to the rule's reverse pass, so where it differentiates the function in
# split mode (an augmented forward and a separate reverse, as for a portable
# export whose caller reads the status) it keeps the slot on the heap until the
# reverse: one allocation per gradient for each slot. A slot per call cost one
# allocation per call site.
_cpp_rule_slot(T) = "rk_rule_result_" * _cpp_type(T)

# A C++ function's body lines, after declarations of the result slots they use.
function _cpp_with_rule_slots(lines)
    body = join(lines, "\n")
    slots = String[]
    for T in _CPP_RULE_SCALAR
        slot = _cpp_rule_slot(T)
        occursin(Regex("\\b" * slot * "\\b"), body) && push!(slots, "$(_cpp_type(T)) $slot{};")
    end
    [slots; lines]
end

function _cpp_derivative_rule_call(ctx, rule, args)
    Name, Inputs = _cpp_rule_name(rule), rule_inputs(rule)
    N = length(Inputs)
    length(args) == N || _cpp_error(ctx, "derivative_rule `", Name, "` takes ", N,
                                    " inputs, got ", length(args))
    values = _CppValue[_cpp_operand(ctx, a) for a in args]
    types = Any[v.T for v in values]
    for (input, T) in zip(Inputs, types)
        _cpp_rule_kind(T) === nothing && _cpp_error(ctx, "derivative_rule `", Name,
            "` input `", input, "` has type ", T, "; C++ rule adapters take Float64, ",
            "Float32, Int64, Int32 or Bool scalars and vectors of Float64, Float32, ",
            "Int64 or Int32")
    end
    !_cpp_rule_has_reverse(rule) && _cpp_error(ctx, "derivative_rule `", Name, "` has no reverse ",
        "branch; cpp_source registers the rule's reverse pass with static Enzyme")
    key = (typeof(rule), Tuple(types), _cpp_is_portable(ctx))
    fname, T = get!(() -> _cpp_rule_functions!(ctx, rule, types), ctx.helpers.cache, key)
    child = _cpp_subcontext(ctx; locals = Dict{Symbol,Any}())
    call = String[]
    _cpp_is_portable(ctx) && push!(call, "rk_context")
    for (value, S) in zip(values, types)
        kind = _cpp_rule_kind(S)
        n = _cpp_name!(child, :rule_input)
        if kind === :vector
            _cpp_line!(child, "auto&& $n = $(value.code);")
            push!(call, "rk_cpp::data_of($n)", "rk_cpp::length($n)")
        else
            _cpp_line!(child, "$(_cpp_type(S)) $n = $(value.code);")
            push!(call, kind === :float ? "&$n" : n)
        end
    end
    out = _cpp_rule_slot(T)
    _cpp_line!(child, "$fname($(join([call; "&$out"], ", ")));")
    _cpp_line!(child, "return $out;")
    _CppValue(_cpp_wrap(ctx, child.lines, T; owned = false), T)
end

# The three functions and the registration of one rule at one set of argument
# types. Returns the primal function's name and the result type.
function _cpp_rule_functions!(ctx, rule, types)
    Name, Inputs, Primal = _cpp_rule_name(rule), rule_inputs(rule), _cpp_rule_primal_spec(rule)
    N = length(Inputs)
    portable = _cpp_is_portable(ctx)
    D = _cpp_rule_mask(rule, types)
    # Prefixed by the exported function's name: several emitted sources may
    # share one translation unit (their runtimes are include-guarded).
    fname = _cpp_name!(ctx, Symbol(ctx.helpers.prefix, :_rule_, Name))
    inputs = [_cpp_name!(ctx, Symbol(:rule_in, i)) for i in 1:N]
    out = _cpp_name!(ctx, :rule_out)
    tape = _cpp_name!(ctx, :rule_tape)
    push!(ctx.taken, "rk_context_shadow", "rk_caller_context", "rk_caller_context_shadow")
    element(S) = _cpp_type(_cpp_rule_kind(S) === :vector ? eltype(S) : S)
    # Parameters of the primal, and of the augmented forward and reverse, where
    # Enzyme passes every argument followed by its shadow.
    primal_params, dual_params = String[], String[]
    for (i, S) in enumerate(types)
        kind, t, x = _cpp_rule_kind(S), element(S), inputs[i]
        if kind === :float
            push!(primal_params, "const $t* $x")
            push!(dual_params, "const $t* $x", "const $t* $(x)_shadow")
        elseif kind === :integer
            push!(primal_params, "$t $x")
            push!(dual_params, "$t $x", "$t $(x)_shadow")
        else
            push!(primal_params, "const $t* $(x)_data", "int64_t $(x)_size")
            push!(dual_params, "const $t* $(x)_data", "const $t* $(x)_data_shadow",
                  "int64_t $(x)_size", "int64_t $(x)_size_shadow")
        end
    end
    # The cut's signature names bound to the generated function's inputs.
    function bound(signature)
        child = _cpp_subcontext(ctx; locals = Dict{Symbol,Any}())
        for (i, S) in enumerate(types)
            kind, input_type, x = _cpp_rule_kind(S), element(S), inputs[i]
            value = if kind === :float
                n = _cpp_name!(child, signature[i])
                push!(child.lines, "const $input_type $n = *$x;")
                _CppValue(n, S)
            elseif kind === :integer
                _CppValue(x, S)
            else
                n = _cpp_name!(child, signature[i])
                push!(child.lines, "rk_cpp::view<$input_type> $n{$(x)_data, $(x)_size};")
                _CppValue(n, S)
            end
            child.locals[signature[i]] = value
        end
        child
    end
    function definition(signature_line, lines, error_return)
        body = join("  " .* _cpp_with_rule_slots(lines), "\n")
        body = replace(body, "__RK_CPP_ERROR_RETURN__" => error_return)
        signature_line * " {\n" * body * "\n}\n"
    end
    context = portable ? "rk_cpp::context& rk_context" : nothing
    # Primal: the rule's primal cut.
    primal = bound(Primal[1])
    _cpp_cut_steps!(primal, Primal[2], getfield(rule, :primal_ops))
    Primal[3] isa Symbol || _cpp_error(ctx, "derivative_rule `", Name,
        "` returns a tuple; C++ rule adapters take one scalar result")
    result = _cpp_operand(primal, primal.locals[Primal[3]])
    T = result.T
    T in _CPP_RULE_SCALAR || _cpp_error(ctx, "derivative_rule `", Name, "` returns ", T,
        "; C++ rule adapters take a Float64 or Float32 scalar result (an array result ",
        "needs storage that outlives the call with a shadow known to Enzyme, which is ",
        "not translated yet)")
    t = _cpp_type(T)
    _cpp_line!(primal, "*$out = $(result.code);")
    params = [context === nothing ? String[] : [context]; primal_params; "$t* $out"]
    definitions = String[definition(
        "RK_CPP_NOINLINE static void $fname($(join(params, ", ")))", primal.lines, "")]
    if D != 0
        stage_spec, back_spec, stage_ops, back_ops, names = _cpp_rule_stage(rule, D)
        # Augmented forward: the staged primal cut, the result, and a tape holding
        # every residual the reverse cut reads.
        augment = bound(stage_spec[1])
        # A data-only input has no derivative in the graph: as the Enzyme.jl
        # adapter rejects an active annotation on it, refuse a distinct shadow
        # (the call's status reports it; a reverse could only drop it).
        for (i, S) in enumerate(types)
            D & (1 << (i - 1)) != 0 && continue
            kind, x = _cpp_rule_kind(S), inputs[i]
            kind === :integer && continue
            shadow, primal = kind === :float ? ("$(x)_shadow", x) : ("$(x)_data_shadow", "$(x)_data")
            _cpp_guard!(augment, "$shadow != $primal", 1,
                "std::invalid_argument(\"RK rule $(Name): data-only input $(Inputs[i]) is active\")")
        end
        _cpp_cut_steps!(augment, stage_spec[2], stage_ops)
        value = _cpp_operand(augment, augment.locals[first(names)])
        value.T == T || _cpp_error(ctx, "derivative_rule `", Name, "`: the staged primal ",
            "returns ", value.T, " where the primal returns ", T)
        _cpp_line!(augment, "*$out = $(value.code);")
        residuals = _CppValue[]
        for name in Base.tail(names)
            r = _cpp_operand(augment, augment.locals[name])
            kind = _cpp_rule_kind(r.T)
            kind === nothing && _cpp_error(ctx, "derivative_rule `", Name, "` retains `",
                name, "` of type ", r.T, " for its reverse; C++ rule adapters retain ",
                "numerical scalars and vectors")
            n = _cpp_name!(augment, name)
            _cpp_line!(augment, "auto&& $n = $(r.code);")
            push!(residuals, _CppValue(n, r.T))
        end
        # The tape (see "Lifetimes" above): none, one scalar by value, a struct of
        # scalars by value, or a heap block.
        tape_kind = _cpp_rule_tape_kind(residuals)
        tape_type, error_tape = if tape_kind === :none
            ("void", "")
        elseif tape_kind === :value
            (_cpp_type(only(residuals).T), _cpp_type(only(residuals).T) * "(0)")
        elseif tape_kind === :struct
            record = _cpp_name!(ctx, Symbol(ctx.helpers.prefix, :_rule_, Name, :_tape))
            fields = join(("$(_cpp_type(r.T)) r$(k - 1);" for (k, r) in enumerate(residuals)), " ")
            push!(definitions, "struct $record { $fields };\n")
            (record, record * "{}")
        else
            ("void*", "nullptr")
        end
        lines = String[]
        if tape_kind === :value
            push!(lines, "return $(only(residuals).code);")
        elseif tape_kind === :struct
            push!(lines, "return $tape_type{$(join(("$(_cpp_type(r.T))($(r.code))" for r in residuals), ", "))};")
        elseif tape_kind === :heap
            size = _cpp_name!(augment, :tape_bytes)
            push!(lines, "std::size_t $size = 0;")
            for r in residuals
                push!(lines, _cpp_rule_kind(r.T) === :vector ?
                    "$size += 8 + ((sizeof($(element(r.T))) * static_cast<std::size_t>(rk_cpp::length($(r.code))) + 7) / 8) * 8;" :
                    "$size += 8;")
            end
            buffer = _cpp_name!(augment, :tape_buffer)
            # The portable runtime takes the tape from the call's workspace.
            push!(lines, "unsigned char* $buffer = static_cast<unsigned char*>(" *
                (portable ? "rk_cpp::workspace_take(rk_context.ws, " : "std::malloc(") * "$size > 0 ? $size : 1));")
            push!(lines, portable ? "if ($buffer == nullptr) { rk_context.error = 5; return nullptr; }" :
                         "if ($buffer == nullptr) throw std::bad_alloc();")
            cursor = _cpp_name!(augment, :tape_cursor)
            push!(lines, "unsigned char* $cursor = $buffer;")
            for r in residuals
                e = element(r.T)
                if _cpp_rule_kind(r.T) === :vector
                    push!(lines, "{ const int64_t rk_n = rk_cpp::length($(r.code)); " *
                        "std::memcpy($cursor, &rk_n, sizeof rk_n); $cursor += 8; " *
                        "if (rk_n > 0) std::memcpy($cursor, rk_cpp::data_of($(r.code)), sizeof($e) * static_cast<std::size_t>(rk_n)); " *
                        "$cursor += ((sizeof($e) * static_cast<std::size_t>(rk_n) + 7) / 8) * 8; }")
                else
                    push!(lines, "{ const $e rk_v = $(r.code); std::memcpy($cursor, &rk_v, sizeof rk_v); $cursor += 8; }")
                end
            end
            push!(lines, "return $buffer;")
        end
        append!(augment.lines, lines)
        aparams = [context === nothing ? String[] :
                   ["rk_cpp::context& rk_context", "rk_cpp::context& rk_context_shadow"];
                   dual_params; "$t* $out"; "$t* $(out)_shadow"]
        push!(definitions, definition("static $tape_type $(fname)_augment($(join(aparams, ", ")))",
                                      augment.lines, error_tape))
        # Reverse: the result's cotangent, the residuals from the tape, the
        # staged reverse cut, and each cotangent added to a distinct shadow.
        reverse = _cpp_subcontext(ctx; locals = Dict{Symbol,Any}())
        covector = _cpp_name!(reverse, :rule_covector)
        lines = String["const $t $covector = *$(out)_shadow;", "*$(out)_shadow = $t(0);"]
        if tape_kind === :heap
            push!(lines, "if ($tape == nullptr) return;")
        elseif portable
            push!(lines, "if (rk_caller_context.error) return;")
        end
        portable && push!(lines, "rk_cpp::context rk_context{0, nullptr, rk_caller_context.ws};")
        signature = back_spec[1]
        length(signature) == length(residuals) + 1 || _cpp_error(ctx, "derivative_rule `",
            Name, "`: the staged reverse reads ", length(signature) - 1, " residuals, the ",
            "staged primal returns ", length(residuals))
        back = _cpp_subcontext(reverse; locals = Dict{Symbol,Any}())
        if tape_kind === :value
            name, r = first(signature), only(residuals)
            e, n = element(r.T), _cpp_name!(reverse, name)
            push!(lines, "$e $n = $tape;")
            back.locals[name] = _CppValue(n, r.T)
        elseif tape_kind === :struct
            for (k, (name, r)) in enumerate(zip(signature, residuals))
                e, n = element(r.T), _cpp_name!(reverse, name)
                push!(lines, "$e $n = $tape.r$(k - 1);")
                back.locals[name] = _CppValue(n, r.T)
            end
        elseif tape_kind === :heap
            cursor = _cpp_name!(reverse, :tape_cursor)
            push!(lines, "const unsigned char* $cursor = static_cast<const unsigned char*>($tape);")
            for (name, r) in zip(signature, residuals)
                e, n = element(r.T), _cpp_name!(reverse, name)
                if _cpp_rule_kind(r.T) === :vector
                    length_name = _cpp_name!(reverse, Symbol(name, :_length))
                    push!(lines, "int64_t $length_name = 0; std::memcpy(&$length_name, $cursor, sizeof $length_name); $cursor += 8;")
                    push!(lines, "rk_cpp::view<$e> $n{reinterpret_cast<const $e*>($cursor), $length_name};")
                    push!(lines, "$cursor += ((sizeof($e) * static_cast<std::size_t>($length_name) + 7) / 8) * 8;")
                else
                    push!(lines, "$e $n{}; std::memcpy(&$n, $cursor, sizeof $n); $cursor += 8;")
                end
                back.locals[name] = _CppValue(n, r.T)
            end
        end
        back.locals[last(signature)] = _CppValue(covector, T)
        _cpp_cut_steps!(back, back_spec[2], back_ops)
        returned = back_spec[3] isa Symbol ? (back_spec[3],) : back_spec[3]
        active = [i for i in 1:N if D & (1 << (i - 1)) != 0]
        length(returned) == length(active) || _cpp_error(ctx, "derivative_rule `", Name,
            "`: the staged reverse returns ", length(returned), " cotangents for ",
            length(active), " differentiable inputs")
        for (i, name) in zip(active, returned)
            c = _cpp_operand(back, back.locals[name])
            S, x = types[i], inputs[i]
            kind, e = _cpp_rule_kind(S), element(S)
            if kind === :float
                _cpp_line!(back, "if ($(x)_shadow != $x) *const_cast<$e*>($(x)_shadow) += $(c.code);")
            elseif kind === :vector
                cn = _cpp_name!(back, Symbol(name, :_cotangent))
                _cpp_line!(back, "auto&& $cn = $(c.code);")
                _cpp_guard!(back, "rk_cpp::length($cn) != $(x)_size", 1,
                            "std::length_error(\"RK rule cotangent length\")")
                _cpp_line!(back, "if ($(x)_data_shadow != $(x)_data) { " *
                    "$e* rk_d = const_cast<$e*>($(x)_data_shadow); " *
                    "for (int64_t rk_i = 0; rk_i < $(x)_size; ++rk_i) " *
                    "rk_d[rk_i] += rk_cpp::data_of($cn)[rk_i]; }")
            else
                _cpp_error(ctx, "derivative_rule `", Name, "` input `", Inputs[i], "` of ",
                           "type ", S, " is differentiable")
            end
        end
        push!(lines, "[&]() {")
        append!(lines, "  " .* back.lines)
        push!(lines, "}();")
        tape_kind === :heap && push!(lines, portable ? "rk_cpp::workspace_give($tape, rk_caller_context.ws);" :
                                                       "std::free($tape);")
        portable && push!(lines, "if (rk_caller_context.error == 0) rk_caller_context.error = rk_context.error;",
                          "rk_cpp::release(rk_context);")
        append!(reverse.lines, lines)
        rparams = [context === nothing ? String[] :
                   ["rk_cpp::context& rk_caller_context", "rk_cpp::context& rk_caller_context_shadow"];
                   dual_params; "$t* $out"; "$t* $(out)_shadow";
                   tape_kind === :none ? String[] : ["$tape_type $tape"]]
        push!(definitions, definition("static void $(fname)_reverse($(join(rparams, ", ")))",
                                      reverse.lines, ""))
        push!(definitions, "void* __enzyme_register_gradient_$fname[3] = " *
              "{(void*)$fname, (void*)$(fname)_augment, (void*)$(fname)_reverse};\n")
    end
    append!(ctx.helpers.definitions, definitions)
    (fname, T)
end
