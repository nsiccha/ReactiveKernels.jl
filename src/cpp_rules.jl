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
# different address, and returns at once where the result's shadow is the result:
# such a result is only compared, as a branch's test, and has no cotangent. Only
# the reverse may compare the two addresses. In split mode Enzyme gives the
# augmented forward an undefined shadow for a slot whose shadow it makes in the
# reverse. A floating-point scalar input is passed by pointer to a
# copy, and the scalar result is written through a pointer. This is the same
# shadow accumulation convention for scalar and vector inputs.
#
# Lifetimes. Enzyme gives a custom rule no protection for memory its pointer
# arguments reach, so the augmented forward returns, as Enzyme's tape, a copy of
# every call-owned residual the reverse cut reads (the rule's `stage_residuals`:
# inputs, the result or intermediates). Portable entry inputs are immutable
# through the complete forward/reverse entry, so their residuals retain the
# pointer and extents instead. The allocation registry distinguishes them
# from call-owned arrays, including views starting inside those allocations.
# Enzyme keeps a returned tape value in its own
# caches until the reverse, so the tape costs no allocation of the rule's own
# when it is a value: nothing when the reverse cut reads no residual, the
# residual itself when it reads one Float64 or Float32 scalar, and a struct of
# them, one field per residual, when it reads several. The reverse takes the
# value tape as its last argument, as the C ABI passes it. Static Enzyme accepts
# a struct tape from libEnzyme `d446e665` (native `dogfood` line) on; earlier
# builds stop `opt` (Enzyme snag `static-c-custom-1a9b45fd`; reproducers in
# benchmark/cpp_export/enzyme_custom_rules). Any other set of residuals, a
# vector or an integer among them, is retained in one heap block, which the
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
# Vector results. A vector result's storage must outlive the call, and its
# shadow must be one Enzyme made: Enzyme drops a `free` of memory it did not
# see allocated (libEnzyme `CallDerivatives.cpp`, "freeing without malloc"),
# so a rule that allocated its own result would leak it, and its shadow, in
# every gradient. The caller therefore allocates the result (`rk_cpp::filled`),
# and needs its length first, which only the primal cut computes. The call is
# two registered functions (`_cpp_rule_vector_functions!`): the stage runs the
# cut into a block and reports the length, the caller allocates, and the emit
# copies the block into the result. The emit reads no input, so Enzyme gives
# its reverse no input shadow (it judges each argument's activity from the
# function's own code): the emit's reverse only moves the result's cotangent
# into the stage's tape, and the stage's reverse, which runs after it, adds
# the cotangents to the inputs' shadows.
#
# Coverage. The result is one Float64 or Float32 scalar, or a vector of
# Float64, Float32, ComplexF64 or ComplexF32; inputs are Float64/Float32 or
# Int64/Int32/Bool scalars, or vectors of Float64, Float32, Int64, Int32,
# ComplexF64 or ComplexF32, and matrices in the portable runtime.
# A complex cotangent is Enzyme's ∂L/∂re + i ∂L/∂im,
# the layout of a complex shadow. A rule without a reverse branch is refused.
# Vector-result adapters select the staged cut from shadow pointer identity;
# scalar-result adapters still run the cut of every differentiable input.
# Forward mode is not registered: static Enzyme's forward mode
# differentiates the generated primal function as ordinary code.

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
        calls!(text) = _each(m -> push!(called, m.match), eachmatch(r"\brk_\w+(?=\()", text))
        _each(calls!, roots)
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
const _CPP_RULE_ELEMENT = (Float64, Float32, Int64, Int32, ComplexF64, ComplexF32)
# The elements of a vector result ("Vector results" above).
const _CPP_RULE_RESULT_ELEMENT = (Float64, Float32, ComplexF64, ComplexF32)

function _cpp_rule_kind(T)
    T in _CPP_RULE_SCALAR && return :float
    T in _CPP_RULE_INTEGER && return :integer
    T <: Vector && eltype(T) in _CPP_RULE_ELEMENT && return :vector
    T <: Matrix && eltype(T) in _CPP_RULE_ELEMENT && return :matrix
    nothing
end
_cpp_rule_array(T) = _cpp_rule_kind(T) in (:vector, :matrix)
_cpp_rule_vector_result(T) = T isa Type && T <: Vector && eltype(T) in _CPP_RULE_RESULT_ELEMENT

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
    for (input, T) in _zip(Inputs, types)
        _cpp_rule_kind(T) === nothing && _cpp_error(ctx, "derivative_rule `", Name,
            "` input `", input, "` has type ", T, "; C++ rule adapters take Float64, ",
            "Float32, Int64, Int32 or Bool scalars and vectors of Float64, Float32, ",
            "Int64, Int32, ComplexF64 or ComplexF32, and matrices in the portable runtime")
        _cpp_rule_kind(T) === :matrix && !_cpp_is_portable(ctx) && _cpp_error(ctx,
            "matrix rule inputs need the portable C++ runtime")
        _cpp_rule_kind(T) === :matrix && push!(ctx.features, :matrix)
    end
    !_cpp_rule_has_reverse(rule) && _cpp_error(ctx, "derivative_rule `", Name, "` has no reverse ",
        "branch; cpp_source registers the rule's reverse pass with static Enzyme")
    key = (typeof(rule), Tuple(types), _cpp_is_portable(ctx))
    fname, T = get!(() -> _cpp_rule_functions!(ctx, rule, types), ctx.helpers.cache, key)
    child = _cpp_subcontext(ctx; locals = Dict{Symbol,Any}())
    call = String[]
    _cpp_is_portable(ctx) && push!(call, "rk_context")
    for (value, S) in _zip(values, types)
        kind = _cpp_rule_kind(S)
        n = _cpp_name!(child, :rule_input)
        if kind in (:vector, :matrix)
            _cpp_line!(child, "auto&& $n = $(value.code);")
            push!(call, "rk_cpp::data_of($n)")
            append!(call, kind === :matrix ? ["rk_cpp::size($n, int64_t(1))", "rk_cpp::size($n, int64_t(2))"] :
                                            ["rk_cpp::length($n)"])
        else
            _cpp_line!(child, "$(_cpp_type(S)) $n = $(value.code);")
            push!(call, kind === :float ? "&$n" : n)
        end
    end
    if _cpp_rule_vector_result(T)
        # Staged in a block, then copied into storage allocated here, where
        # Enzyme sees the allocation ("Vector results" above).
        e, portable = _cpp_type(eltype(T)), _cpp_is_portable(ctx)
        handle, len, out = (_cpp_name!(child, n) for n in (:rule_handle, :rule_length, :rule_result))
        _cpp_line!(child, "void* $handle = nullptr;")
        _cpp_line!(child, "int64_t $len = 0;")
        _cpp_line!(child, "$fname($(join([call; "&$handle"; "&$len"], ", ")));")
        _cpp_line!(child, "auto $out = rk_cpp::filled<$e>($len, $e{});")
        emit = [portable ? ["rk_context"] : String[]; "&$handle"; portable ? "$out.data" : "$out.data()"; len]
        _cpp_line!(child, "$(fname)_emit($(join(emit, ", ")));")
        _cpp_line!(child, "return $out;")
        return _CppValue(_cpp_wrap(ctx, child.lines, T), T, true)
    end
    out = _cpp_rule_slot(T)
    _cpp_line!(child, "$fname($(join([call; "&$out"], ", ")));")
    _cpp_line!(child, "return $out;")
    _CppValue(_cpp_wrap(ctx, child.lines, T; owned = false), T)
end

# Lines of the primal function that read each input its cut leaves unread, one
# that only the reverse needs. An array counts as unread even where the cut names
# it, since a step may read no more of it than its size. LLVM passes an arbitrary value (`poison`) for an
# argument the callee does not read, and drops stores to memory it does not read
# (dead argument and dead store elimination, before Enzyme runs), and Enzyme
# hands the reverse the call's own arguments. A volatile object keeps each read.
function _cpp_rule_unread_inputs((signature, steps, result), types, inputs, element)
    read = Set{Any}((result,))
    for (outputs, operation, operands) in steps
        # A check of a declared type names its input and leaves no code.
        outputs === nothing || operation === :local || union!(read, operands)
    end
    lines = String[]
    for (name, S, x) in _zip(signature, types, inputs)
        kind, t = _cpp_rule_kind(S), element(S)
        name in read && kind in (:integer, :float) && continue
        if kind === :integer
            push!(lines, "{ volatile $t rk_read = $x; (void)rk_read; }")
        elseif kind === :float
            push!(lines, "{ volatile $t rk_read = *$x; (void)rk_read; }")
        else
            sizes = kind === :matrix ? ["$(x)_rows", "$(x)_cols"] : ["$(x)_size"]
            _each(n -> push!(lines, "{ volatile int64_t rk_read = $n; (void)rk_read; }"), sizes)
            push!(lines, "if ($(join(sizes, " > 0 && ")) > 0) { " *
                         "volatile unsigned char rk_read = *reinterpret_cast<const unsigned char*>($(x)_data); (void)rk_read; }")
        end
    end
    lines
end

# The three functions and the registration of one rule at one set of argument
# types (two primal functions, each registered, for a vector result). Returns
# the primal function's name and the result type.
function _cpp_rule_functions!(ctx, rule, types)
    _cpp_is_portable(ctx) && (ctx = _cpp_helper_context(ctx))
    Name, Inputs, Primal = _cpp_rule_name(rule), rule_inputs(rule), _cpp_rule_primal_spec(rule)
    N = length(Inputs)
    portable = _cpp_is_portable(ctx)
    D = _cpp_rule_mask(rule, types)
    # A gradient entry then returns a failure of this rule's own passes.
    portable && D != 0 && push!(ctx.features, :rule_reverse)
    fname = portable ? "rk_helper" : _cpp_name!(ctx, Symbol(ctx.helpers.prefix, :_rule_, Name))
    inputs = [_cpp_name!(ctx, Symbol(:rule_in, i)) for i in 1:N]
    out = _cpp_name!(ctx, :rule_out)
    tape = _cpp_name!(ctx, :rule_tape)
    push!(ctx.taken, "rk_context_shadow", "rk_caller_context", "rk_caller_context_shadow")
    element(S) = _cpp_type(_cpp_rule_array(S) ? eltype(S) : S)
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
            push!(primal_params, "const $t* $(x)_data")
            push!(dual_params, "const $t* $(x)_data", "const $t* $(x)_data_shadow")
            for dim in (kind === :matrix ? (:rows, :cols) : (:size,))
                push!(primal_params, "int64_t $(x)_$dim")
                push!(dual_params, "int64_t $(x)_$dim", "int64_t $(x)_$(dim)_shadow")
            end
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
                if kind === :matrix
                    push!(child.lines, "rk_cpp::matrix_view<$input_type> $n{$(x)_data, $(x)_rows, $(x)_cols};")
                else
                    push!(child.lines, "rk_cpp::view<$input_type> $n{$(x)_data, $(x)_size};")
                end
                _CppValue(n, S)
            end
            child.locals[signature[i]] = value
        end
        if portable
            scope = _cpp_name!(child, :rule_temporaries)
            push!(child.lines, "rk_cpp::rule_scope $scope{rk_context, rk_context.first};")
        end
        child
    end
    context = portable ? "rk_cpp::context& rk_context" : nothing
    a = (; Name, Inputs, N, portable, D, fname, inputs, out, tape, types, element,
         context, primal_params, dual_params)
    # Primal: the rule's primal cut.
    primal = bound(Primal[1])
    append!(primal.lines, _cpp_rule_unread_inputs(Primal, types, inputs, element))
    # The same for the context, which a rule of plain operations never reads.
    portable && D != 0 &&
        push!(primal.lines, "{ volatile int rk_read = rk_context.error; (void)rk_read; }")
    _cpp_cut_steps!(primal, Primal[2], getfield(rule, :primal_ops))
    Primal[3] isa Symbol || _cpp_error(ctx, "derivative_rule `", Name,
        "` returns a tuple; C++ rule adapters take one scalar or vector result")
    result = _cpp_operand(primal, primal.locals[Primal[3]])
    T = result.T
    if _cpp_rule_vector_result(T)
        definitions = _cpp_rule_vector_functions!(ctx, rule, a, bound, primal, result)
        return (_cpp_rule_helpers!(ctx, fname, definitions), T)
    end
    T in _CPP_RULE_SCALAR || _cpp_error(ctx, "derivative_rule `", Name, "` returns ", T,
        "; C++ rule adapters take a Float64 or Float32 scalar result or a vector of ",
        "Float64, Float32, ComplexF64 or ComplexF32")
    t = _cpp_type(T)
    _cpp_line!(primal, "*$out = $(result.code);")
    params = [context === nothing ? String[] : [context]; primal_params; "$t* $out"]
    definitions = String[_cpp_rule_definition(
        "RK_CPP_NOINLINE static void $fname($(join(params, ", ")))", primal.lines, "")]
    if D != 0
        stage_spec, back_spec, stage_ops, back_ops, names = _cpp_rule_stage(rule, D)
        # Augmented forward: the staged primal cut, the result, and a tape holding
        # every residual the reverse cut reads.
        augment = bound(stage_spec[1])
        portable && pushfirst!(augment.lines, _cpp_rule_forward_errors(augment))
        _cpp_rule_data_only_guards!(augment, a)
        _cpp_cut_steps!(augment, stage_spec[2], stage_ops)
        value = _cpp_operand(augment, augment.locals[first(names)])
        value.T == T || _cpp_error(ctx, "derivative_rule `", Name, "`: the staged primal ",
            "returns ", value.T, " where the primal returns ", T)
        _cpp_line!(augment, "*$out = $(value.code);")
        residuals = _cpp_rule_residuals!(ctx, augment, Base.tail(names), Name)
        # The tape (see "Lifetimes" above): none, one scalar by value, a struct of
        # scalars by value, or a heap block.
        tape_kind = _cpp_rule_tape_kind(residuals)
        tape_type, error_tape = if tape_kind === :none
            ("void", "")
        elseif tape_kind === :value
            (_cpp_type(only(residuals).T), _cpp_type(only(residuals).T) * "(0)")
        elseif tape_kind === :struct
            record = portable ? "rk_helper_tape" :
                _cpp_name!(ctx, Symbol(ctx.helpers.prefix, :_rule_, Name, :_tape))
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
            append!(lines, _cpp_rule_heap_size_lines(size, residuals, element; portable))
            buffer = _cpp_name!(augment, :tape_buffer)
            # The portable runtime takes the tape from the call's workspace.
            push!(lines, "unsigned char* $buffer = static_cast<unsigned char*>(" *
                _cpp_rule_take(portable, "rk_context.ws", "$size > 0 ? $size : 1") * ");")
            push!(lines, portable ? "if (RK_CPP_UNLIKELY($buffer == nullptr)) { rk_context.error = 5; return nullptr; }" :
                         "if ($buffer == nullptr) throw std::bad_alloc();")
            cursor = _cpp_name!(augment, :tape_cursor)
            push!(lines, "unsigned char* $cursor = $buffer;")
            append!(lines, _cpp_rule_heap_write_lines(cursor, residuals, element; portable))
            push!(lines, "return $buffer;")
        end
        append!(augment.lines, lines)
        aparams = [context === nothing ? String[] :
                   ["rk_cpp::context& rk_context", "rk_cpp::context& rk_context_shadow"];
                   dual_params; "$t* $out"; "$t* $(out)_shadow"]
        push!(definitions, _cpp_rule_definition("static $tape_type $(fname)_augment($(join(aparams, ", ")))",
                                                augment.lines, error_tape))
        # Reverse: the result's cotangent, the residuals from the tape, the
        # staged reverse cut, and each cotangent added to a distinct shadow.
        reverse = _cpp_subcontext(ctx; locals = Dict{Symbol,Any}())
        covector = _cpp_name!(reverse, :rule_covector)
        # A constant result ("ABI" above): its shadow is the result itself, which
        # is no cotangent and must keep its value. A heap tape still goes back.
        give = tape_kind === :heap ? _cpp_rule_give(portable, tape, "rk_caller_context.ws") * " " : ""
        lines = String["if ($(out)_shadow == $out) { $(give)return; }",
                       "const $t $covector = *$(out)_shadow;", "*$(out)_shadow = $t(0);"]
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
            for (k, (name, r)) in enumerate(_zip(signature, residuals))
                e, n = element(r.T), _cpp_name!(reverse, name)
                push!(lines, "$e $n = $tape.r$(k - 1);")
                back.locals[name] = _CppValue(n, r.T)
            end
        elseif tape_kind === :heap
            cursor = _cpp_name!(reverse, :tape_cursor)
            push!(lines, "const unsigned char* $cursor = static_cast<const unsigned char*>($tape);")
            _cpp_rule_heap_read!(lines, reverse, back, signature, residuals, cursor, element)
        end
        back.locals[last(signature)] = _CppValue(covector, T)
        _cpp_cut_steps!(back, back_spec[2], back_ops)
        _cpp_rule_accumulate!(ctx, back, back_spec, a)
        push!(lines, "[&]() {")
        append!(lines, "  " .* back.lines)
        push!(lines, "}();")
        tape_kind === :heap && push!(lines, _cpp_rule_give(portable, tape, "rk_caller_context.ws"))
        portable && push!(lines, "rk_cpp::rule_failed(rk_caller_context, rk_context.error);",
                          "rk_cpp::release(rk_context);")
        append!(reverse.lines, lines)
        rparams = [context === nothing ? String[] :
                   ["rk_cpp::context& rk_caller_context", "rk_cpp::context& rk_caller_context_shadow"];
                   dual_params; "$t* $out"; "$t* $(out)_shadow";
                   tape_kind === :none ? String[] : ["$tape_type $tape"]]
        push!(definitions, _cpp_rule_definition("static void $(fname)_reverse($(join(rparams, ", ")))",
                                                reverse.lines, ""))
        push!(definitions, _cpp_rule_registration(fname; portable))
    end
    (_cpp_rule_helpers!(ctx, fname, definitions), T)
end

function _cpp_rule_helpers!(ctx, name, definitions)
    if !_cpp_is_portable(ctx)
        # `_cpp_shared_helper!` finishes the portable ones.
        push!(ctx.helpers.definitions, _cpp_finished(ctx, join(definitions, "\n")))
        return name
    end
    symbols = [name * suffix for suffix in
        ("", "_tape", "_augment", "_reverse", "_emit", "_emit_augment", "_emit_reverse")]
    for definition in definitions
        append!(symbols, (m.match for m in eachmatch(Regex("\\b" * name * "_activity[0-9]+_(?:augment|reverse)\\b"), definition)))
    end
    unique!(symbols)
    append!(symbols, ["__enzyme_register_gradient_" * name,
                      "__enzyme_register_gradient_" * name * "_emit"])
    _cpp_shared_helper!(ctx, join(definitions, "\n"), symbols)
end

_cpp_rule_registration(f; portable = false) =
    (portable ? "__attribute__((used)) static " : "") * "void* __enzyme_register_gradient_$f[3] = " *
    "{(void*)$f, (void*)$(f)_augment, (void*)$(f)_reverse};\n"

function _cpp_rule_definition(signature_line, lines, error_return)
    body = join("  " .* _cpp_with_rule_slots(lines), "\n")
    body = replace(body, "__RK_CPP_ERROR_RETURN__" => error_return)
    signature_line * " {\n" * body * "\n}\n"
end

# A heap block for a tape or a staged vector result: the portable runtime takes
# it from the call's workspace and gives it back there.
_cpp_rule_take(portable, ws, bytes) =
    portable ? "rk_cpp::workspace_take($ws, $bytes)" : "std::malloc($bytes)"
_cpp_rule_give(portable, block, ws) =
    portable ? "rk_cpp::workspace_give($block, $ws);" : "std::free($block);"

# The first line of a portable augmented forward: its error reaches the entry.
_cpp_rule_forward_errors(augment) =
    "rk_cpp::rule_forward $(_cpp_name!(augment, :rule_errors)){rk_context};"

# A data-only input has no derivative in the graph: as the Enzyme.jl adapter
# rejects an active annotation on it, refuse a distinct shadow (the call's
# status reports it; a reverse could only drop it).
function _cpp_rule_data_only_guards!(augment, a)
    for (i, S) in enumerate(a.types)
        a.D & (1 << (i - 1)) != 0 && continue
        kind, x = _cpp_rule_kind(S), a.inputs[i]
        kind === :integer && continue
        shadow, primal = kind === :float ? ("$(x)_shadow", x) : ("$(x)_data_shadow", "$(x)_data")
        _cpp_guard!(augment, "$shadow != $primal", 1,
            "std::invalid_argument(\"RK rule $(a.Name): data-only input $(a.Inputs[i]) is active\")")
    end
end

# The residuals the staged reverse reads, bound to names in the augmented forward.
function _cpp_rule_residuals!(ctx, augment, names, Name)
    residuals = _CppValue[]
    for name in names
        r = _cpp_operand(augment, augment.locals[name])
        _cpp_rule_kind(r.T) === nothing && _cpp_error(ctx, "derivative_rule `", Name,
            "` retains `", name, "` of type ", r.T, " for its reverse; C++ rule adapters ",
            "retain numerical scalars, vectors and matrices")
        n = _cpp_name!(augment, name)
        _cpp_line!(augment, "auto&& $n = $(r.code);")
        push!(residuals, _CppValue(n, r.T))
    end
    residuals
end

# Array residuals store two extents and a pointer in three 8-byte slots. A null
# pointer denotes a snapshot following that header; otherwise it is immutable
# caller storage, whose lifetime includes the entry's reverse pass. Exception
# runtime arrays have no context ownership registry and are always copied.
_cpp_rule_borrowable(r, portable) = portable ?
    "rk_cpp::rule_borrowable(rk_context, rk_cpp::data_of($(r.code)))" : "false"
function _cpp_rule_heap_size_lines(size, residuals, element; portable = false)
    map(residuals) do r
        _cpp_rule_array(r.T) ?
            "$size += 24 + ($(_cpp_rule_borrowable(r, portable)) ? 0 : " *
                "((sizeof($(element(r.T))) * static_cast<std::size_t>(rk_cpp::length($(r.code))) + 7) / 8) * 8);" :
            "$size += 8;"
    end
end

function _cpp_rule_heap_write_lines(cursor, residuals, element; portable = false)
    map(residuals) do r
        e = element(r.T)
        if _cpp_rule_array(r.T)
            matrix = _cpp_rule_kind(r.T) === :matrix
            rows = matrix ? "rk_cpp::size($(r.code), int64_t(1))" : "rk_cpp::length($(r.code))"
            cols = matrix ? "rk_cpp::size($(r.code), int64_t(2))" : "int64_t(1)"
            "{ const int64_t rk_rows = $rows, rk_cols = $cols, rk_n = rk_rows * rk_cols; " *
                "const $e* rk_p = $(_cpp_rule_borrowable(r, portable)) ? rk_cpp::data_of($(r.code)) : nullptr; " *
                "std::memcpy($cursor, &rk_rows, 8); std::memcpy($cursor + 8, &rk_cols, 8); " *
                "std::memset($cursor + 16, 0, 8); std::memcpy($cursor + 16, &rk_p, sizeof rk_p); $cursor += 24; " *
                "if (rk_p == nullptr) { " *
                "if (rk_n > 0) std::memcpy($cursor, rk_cpp::data_of($(r.code)), sizeof($e) * static_cast<std::size_t>(rk_n)); " *
                "$cursor += ((sizeof($e) * static_cast<std::size_t>(rk_n) + 7) / 8) * 8; } }"
        else
            "{ const $e rk_v = $(r.code); std::memcpy($cursor, &rk_v, sizeof rk_v); $cursor += 8; }"
        end
    end
end

function _cpp_rule_heap_read!(lines, reverse, back, signature, residuals, cursor, element)
    for (name, r) in _zip(signature, residuals)
        e, n = element(r.T), _cpp_name!(reverse, name)
        if _cpp_rule_array(r.T)
            length_name = _cpp_name!(reverse, Symbol(name, :_length))
            rows, cols, pointer = (_cpp_name!(reverse, Symbol(name, s)) for s in (:_rows, :_cols, :_pointer))
            push!(lines, "int64_t $rows = 0, $cols = 0; const $e* $pointer = nullptr;",
                "std::memcpy(&$rows, $cursor, 8); std::memcpy(&$cols, $cursor + 8, 8);",
                "std::memcpy(&$pointer, $cursor + 16, sizeof $pointer); $cursor += 24;",
                "const int64_t $length_name = $rows * $cols;")
            view = _cpp_rule_kind(r.T) === :matrix ? "matrix_view" : "view"
            dims = view == "matrix_view" ? "$rows, $cols" : length_name
            push!(lines, "rk_cpp::$view<$e> $n{$pointer == nullptr ? reinterpret_cast<const $e*>($cursor) : $pointer, $dims};")
            push!(lines, "if ($pointer == nullptr) $cursor += ((sizeof($e) * static_cast<std::size_t>($length_name) + 7) / 8) * 8;")
        else
            push!(lines, "$e $n{}; std::memcpy(&$n, $cursor, sizeof $n); $cursor += 8;")
        end
        back.locals[name] = _CppValue(n, r.T)
    end
end

# Each cotangent of the staged reverse cut, added to its input's shadow where
# that shadow is a distinct address.
function _cpp_rule_accumulate!(ctx, back, back_spec, a)
    (; Name, Inputs, N, D, types, inputs, element) = a
    returned = back_spec[3] isa Symbol ? (back_spec[3],) : back_spec[3]
    active = [i for i in 1:N if D & (1 << (i - 1)) != 0]
    length(returned) == length(active) || _cpp_error(ctx, "derivative_rule `", Name,
        "`: the staged reverse returns ", length(returned), " cotangents for ",
        length(active), " differentiable inputs")
    for (i, name) in _zip(active, returned)
        c = _cpp_operand(back, back.locals[name])
        S, x = types[i], inputs[i]
        kind, e = _cpp_rule_kind(S), element(S)
        if kind === :float
            _cpp_line!(back, "if ($(x)_shadow != $x) *const_cast<$e*>($(x)_shadow) += $(c.code);")
        elseif kind in (:vector, :matrix)
            # A complex cotangent of a real input has no C++ conversion: the
            # graph takes its real part (`real.(...)`).
            _cpp_is_complex(eltype(c.T)) && !_cpp_is_complex(eltype(S)) && _cpp_error(ctx,
                "derivative_rule `", Name, "`: the cotangent of the real input `", Inputs[i],
                "` is a ", c.T, "; the graph must return its real part")
            cn = _cpp_name!(back, Symbol(name, :_cotangent))
            _cpp_line!(back, "auto&& $cn = $(c.code);")
            length_code = kind === :matrix ? "($(x)_rows * $(x)_cols)" : "$(x)_size"
            shape_error = kind === :matrix ?
                "rk_cpp::size($cn, int64_t(1)) != $(x)_rows || rk_cpp::size($cn, int64_t(2)) != $(x)_cols" :
                "rk_cpp::length($cn) != $length_code"
            _cpp_guard!(back, shape_error, 1,
                        "std::length_error(\"RK rule cotangent length\")")
            _cpp_line!(back, "if ($(x)_data_shadow != $(x)_data) { " *
                "$e* rk_d = const_cast<$e*>($(x)_data_shadow); " *
                "for (int64_t rk_i = 0; rk_i < $length_code; ++rk_i) " *
                "rk_d[rk_i] += rk_cpp::data_of($cn)[rk_i]; }")
        else
            _cpp_error(ctx, "derivative_rule `", Name, "` input `", Inputs[i], "` of ",
                       "type ", S, " is differentiable")
        end
    end
end

# A vector result ("Vector results" above). Two registered functions: the
# stage computes the result into a block and reports its length, the caller
# allocates the result there, and the emit copies the block into it.
#
#   result block: [length][gradient block or null][elements]
#   gradient block: [length][activity mask][covector elements, padded to 8 bytes][residuals]
#
# The stage's augmented forward makes both blocks; the emit gives the result
# block back, returns the gradient block as its tape, and its reverse adds the
# result's shadow into the covector there. The stage's reverse, which Enzyme
# runs after it, reads the covector and the residuals, adds each cotangent to
# its input's shadow and gives the gradient block back. Each function gives
# back what it alone holds, so a call Enzyme runs as its primal (an inactive
# result, or inactive inputs) leaves no block behind and no covector unread.
function _cpp_rule_vector_functions!(ctx, rule, a, bound, primal, result)
    (; Name, N, portable, D, fname, out, tape, element, context, primal_params, dual_params) = a
    T = result.T
    e = _cpp_type(eltype(T))
    handle, len = _cpp_name!(ctx, :rule_handle), _cpp_name!(ctx, :rule_length)
    block_bytes(m) = "16 + sizeof($e) * static_cast<std::size_t>($m)"
    covector_bytes(m) = "((sizeof($e) * static_cast<std::size_t>($m) + 7) / 8) * 8"
    # Copy a staged value into a new result block whose header names `gradient`.
    function stage_lines(value, gradient)
        m, block = _cpp_name!(ctx, :rule_count), _cpp_name!(ctx, :rule_block)
        String["const int64_t $m = rk_cpp::length($value);",
               "unsigned char* $block = static_cast<unsigned char*>(" *
                   _cpp_rule_take(portable, "rk_context.ws", block_bytes(m)) * ");",
               "if (RK_CPP_UNLIKELY($block == nullptr)) { " * (gradient == "nullptr" ? "" :
                   "if ($gradient != nullptr) " * _cpp_rule_give(portable, gradient, "rk_context.ws") * " ") *
                   (portable ? "rk_context.error = 5; return __RK_CPP_ERROR_RETURN__; }" : "throw std::bad_alloc(); }"),
               "std::memcpy($block, &$m, sizeof $m);",
               "{ void* rk_g = $gradient; std::memcpy($block + 8, &rk_g, sizeof rk_g); }",
               "if ($m > 0) std::memcpy($block + 16, rk_cpp::data_of($value), sizeof($e) * static_cast<std::size_t>($m));",
               "*$handle = $block;", "*$len = $m;"], m, block
    end
    # Primal stage and emit.
    value = _cpp_name!(primal, :rule_value)
    _cpp_line!(primal, "auto&& $value = $(result.code);")
    lines, _, _ = stage_lines(value, "nullptr")
    append!(primal.lines, lines)
    prepend!(primal.lines, ["*$handle = nullptr;", "*$len = 0;"])
    params = [context === nothing ? String[] : [context]; primal_params; "void** $handle"; "int64_t* $len"]
    definitions = String[_cpp_rule_definition(
        "RK_CPP_NOINLINE static void $fname($(join(params, ", ")))", primal.lines, "")]
    emit_lines(gradient_return) = String[
        "unsigned char* rk_block = static_cast<unsigned char*>(*$handle);",
        "if (rk_block == nullptr) return$(gradient_return === nothing ? "" : " nullptr");",
        "*$handle = nullptr;",
        (gradient_return === nothing ? String[] :
            ["void* rk_gradient = nullptr; std::memcpy(&rk_gradient, rk_block + 8, sizeof rk_gradient);"])...,
        "if ($out != nullptr && $len > 0) std::memcpy($out, rk_block + 16, sizeof($e) * static_cast<std::size_t>($len));",
        _cpp_rule_give(portable, "rk_block", "rk_context.ws"),
        (gradient_return === nothing ? String[] : ["return rk_gradient;"])...]
    eparams = [context === nothing ? String[] : [context]; "void** $handle"; "$e* $out"; "int64_t $len"]
    push!(definitions, _cpp_rule_definition("RK_CPP_NOINLINE static void $(fname)_emit($(join(eparams, ", ")))",
                                            emit_lines(nothing), ""))
    D == 0 && return definitions
    hparams = ["void** $handle", "void** $(handle)_shadow", "int64_t* $len", "int64_t* $(len)_shadow"]
    aparams = [context === nothing ? String[] :
               ["rk_cpp::context& rk_context", "rk_cpp::context& rk_context_shadow"]; dual_params; hparams]
    rparams = [context === nothing ? String[] :
               ["rk_cpp::context& rk_caller_context", "rk_cpp::context& rk_caller_context_shadow"];
               dual_params; hparams; "void* $tape"]
    arguments(parameters) = join(last.(split.(parameters)), ", ")
    masks = Int[]
    mask = D
    while mask != 0
        push!(masks, mask)
        mask = (mask - 1) & D
    end
    reverse!(masks)
    for mask in masks
        cut = (; a..., D = mask, fname = "$(fname)_activity$mask")
        append!(definitions, _cpp_rule_vector_cut!(ctx, rule, cut, bound, T,
                                                   handle, len, stage_lines, covector_bytes))
    end
    # Enzyme's registered-rule ABI gives a constant pointer its primal pointer
    # as shadow. This selects the graph's cuts; no activity annotation is added
    # to the differentiated program.
    choices = String[]
    for (i, S) in enumerate(a.types)
        bit = 1 << (i - 1)
        D & bit == 0 && continue
        x = a.inputs[i]
        pointer = _cpp_rule_kind(S) === :float ? x : "$(x)_data"
        push!(choices, "($(pointer)_shadow != $pointer ? $bit : 0)")
    end
    select = _cpp_subcontext(ctx)
    portable && push!(select.lines, _cpp_rule_forward_errors(select))
    _cpp_rule_data_only_guards!(select, a)
    push!(select.lines, "const int64_t rk_activity = " * join(choices, " | ") * ";",
          "switch (rk_activity) {")
    for mask in masks
        push!(select.lines, "case $mask: return $(fname)_activity$(mask)_augment($(arguments(aparams)));")
    end
    push!(select.lines, "default:", "  $fname($(arguments(params)));",
          "  if ($(handle)_shadow != $handle) *$(handle)_shadow = *$handle;",
          "  if ($(len)_shadow != $len) *$(len)_shadow = *$len;",
          "  return nullptr;", "}")
    push!(definitions, _cpp_rule_definition("static void* $(fname)_augment($(join(aparams, ", ")))",
                                            select.lines, "nullptr"))
    reverse_lines = String["if ($tape == nullptr) return;", "int64_t rk_activity = 0;",
        "std::memcpy(&rk_activity, static_cast<const unsigned char*>($tape) + 8, sizeof rk_activity);",
        "switch (rk_activity) {"]
    for mask in masks
        push!(reverse_lines, "case $mask: $(fname)_activity$(mask)_reverse($(arguments(rparams))); return;")
    end
    push!(reverse_lines, "}")
    push!(definitions, _cpp_rule_definition("static void $(fname)_reverse($(join(rparams, ", ")))",
                                            reverse_lines, ""))
    push!(definitions, _cpp_rule_registration(fname; portable))
    # The emit's augmented forward and reverse.
    ehparams = [context === nothing ? String[] :
                ["rk_cpp::context& rk_context", "rk_cpp::context& rk_context_shadow"];
                "void** $handle"; "void** $(handle)_shadow"; "$e* $out"; "$e* $(out)_shadow";
                "int64_t $len"; "int64_t $(len)_shadow"]
    push!(definitions, _cpp_rule_definition("static void* $(fname)_emit_augment($(join(ehparams, ", ")))",
                                            emit_lines(true), "nullptr"))
    rlines = String["if ($(out)_shadow == nullptr || $(out)_shadow == $out) return;",
        "$e* rk_c = $tape == nullptr ? nullptr : reinterpret_cast<$e*>(static_cast<unsigned char*>($tape) + 16);",
        "for (int64_t rk_i = 0; rk_i < $len; ++rk_i) { " *
            "if (rk_c != nullptr) rk_c[rk_i] += $(out)_shadow[rk_i]; $(out)_shadow[rk_i] = $e{}; }"]
    ereverse = replace.(ehparams, "rk_context" => "rk_caller_context")
    push!(definitions, _cpp_rule_definition("static void $(fname)_emit_reverse($(join([ereverse; "void* $tape"], ", ")))",
                                            rlines, ""))
    push!(definitions, _cpp_rule_registration("$(fname)_emit"; portable))
    definitions
end

# One pair per structural activity cut. Each cut keeps only its own residuals;
# dimensions and numerical data never select or replicate a generated body.
function _cpp_rule_vector_cut!(ctx, rule, a, bound, T, handle, len, stage_lines, covector_bytes)
    (; Name, portable, D, fname, out, tape, element, context, dual_params) = a
    e = _cpp_type(eltype(T))
    definitions = String[]
    stage_spec, back_spec, stage_ops, back_ops, names = _cpp_rule_stage(rule, D)
    # The stage's augmented forward: the staged cut, the gradient block with a
    # zero covector and the residuals, then the result block.
    augment = bound(stage_spec[1])
    prepend!(augment.lines, ["*$handle = nullptr;", "*$len = 0;",
        "if ($(handle)_shadow != $handle) *$(handle)_shadow = nullptr;",
        "if ($(len)_shadow != $len) *$(len)_shadow = 0;"])
    _cpp_cut_steps!(augment, stage_spec[2], stage_ops)
    staged = _cpp_operand(augment, augment.locals[first(names)])
    staged.T == T || _cpp_error(ctx, "derivative_rule `", Name, "`: the staged primal ",
        "returns ", staged.T, " where the primal returns ", T)
    value = _cpp_name!(augment, :rule_value)
    _cpp_line!(augment, "auto&& $value = $(staged.code);")
    residuals = _cpp_rule_residuals!(ctx, augment, Base.tail(names), Name)
    m, size, gradient = _cpp_name!(augment, :rule_count), _cpp_name!(augment, :tape_bytes), _cpp_name!(augment, :rule_gradient)
    lines = String["const int64_t $m = rk_cpp::length($value);",
                   "std::size_t $size = 16 + $(covector_bytes(m));"]
    append!(lines, _cpp_rule_heap_size_lines(size, residuals, element; portable))
    push!(lines, "unsigned char* $gradient = static_cast<unsigned char*>(" *
        _cpp_rule_take(portable, "rk_context.ws", size) * ");",
        portable ? "if (RK_CPP_UNLIKELY($gradient == nullptr)) { rk_context.error = 5; return nullptr; }" :
                   "if ($gradient == nullptr) throw std::bad_alloc();",
        "std::memcpy($gradient, &$m, sizeof $m);",
        "{ const int64_t rk_mask = $D; std::memcpy($gradient + 8, &rk_mask, sizeof rk_mask); }",
        "{ $e* rk_c = reinterpret_cast<$e*>($gradient + 16); for (int64_t rk_i = 0; rk_i < $m; ++rk_i) rk_c[rk_i] = $e{}; }")
    if !isempty(residuals)
        cursor = _cpp_name!(augment, :tape_cursor)
        push!(lines, "unsigned char* $cursor = $gradient + 16 + $(covector_bytes(m));")
        append!(lines, _cpp_rule_heap_write_lines(cursor, residuals, element; portable))
    end
    stage, _, _ = stage_lines(value, gradient)
    append!(lines, stage)
    push!(lines, "if ($(handle)_shadow != $handle) *$(handle)_shadow = *$handle;",
          "if ($(len)_shadow != $len) *$(len)_shadow = $m;", "return $gradient;")
    append!(augment.lines, lines)
    hparams = ["void** $handle", "void** $(handle)_shadow", "int64_t* $len", "int64_t* $(len)_shadow"]
    aparams = [context === nothing ? String[] :
               ["rk_cpp::context& rk_context", "rk_cpp::context& rk_context_shadow"]; dual_params; hparams]
    push!(definitions, _cpp_rule_definition("static void* $(fname)_augment($(join(aparams, ", ")))",
                                            augment.lines, "nullptr"))
    # The stage's reverse: the covector and residuals from the gradient block.
    reverse = _cpp_subcontext(ctx; locals = Dict{Symbol,Any}())
    lines = String["if ($tape == nullptr) return;"]
    portable && push!(lines, "rk_cpp::context rk_context{0, nullptr, rk_caller_context.ws};")
    count, covector = _cpp_name!(reverse, :rule_count), _cpp_name!(reverse, :rule_covector)
    block = _cpp_name!(reverse, :rule_gradient)
    push!(lines, "const unsigned char* $block = static_cast<const unsigned char*>($tape);",
          "int64_t $count = 0; std::memcpy(&$count, $block, sizeof $count);",
          "rk_cpp::view<$e> $covector{reinterpret_cast<const $e*>($block + 16), $count};")
    signature = back_spec[1]
    length(signature) == length(residuals) + 1 || _cpp_error(ctx, "derivative_rule `",
        Name, "`: the staged reverse reads ", length(signature) - 1, " residuals, the ",
        "staged primal returns ", length(residuals))
    back = _cpp_subcontext(reverse; locals = Dict{Symbol,Any}())
    if !isempty(residuals)
        cursor = _cpp_name!(reverse, :tape_cursor)
        push!(lines, "const unsigned char* $cursor = $block + 16 + $(covector_bytes(count));")
        _cpp_rule_heap_read!(lines, reverse, back, signature, residuals, cursor, element)
    end
    back.locals[last(signature)] = _CppValue(covector, T)
    _cpp_cut_steps!(back, back_spec[2], back_ops)
    _cpp_rule_accumulate!(ctx, back, back_spec, a)
    push!(lines, "[&]() {")
    append!(lines, "  " .* back.lines)
    push!(lines, "}();", _cpp_rule_give(portable, tape, "rk_caller_context.ws"))
    portable && push!(lines, "rk_cpp::rule_failed(rk_caller_context, rk_context.error);",
                      "rk_cpp::release(rk_context);")
    append!(reverse.lines, lines)
    rparams = [context === nothing ? String[] :
               ["rk_cpp::context& rk_caller_context", "rk_cpp::context& rk_caller_context_shadow"];
               dual_params; hparams; "void* $tape"]
    push!(definitions, _cpp_rule_definition("static void $(fname)_reverse($(join(rparams, ", ")))",
                                            reverse.lines, ""))
    definitions
end
