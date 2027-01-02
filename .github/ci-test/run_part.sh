# run_part.sh NAME COMMAND...: runs a part of the tests, then compares the files it listed ("TEST_FILE queued") with those it
# finished ("passed" or "failed"). Ends red if a file is red, if one was listed and not finished, or if none was listed.
set -o pipefail
name=$1; shift; log=$RUNNER_TEMP/$name.log; s=0
timeout -k 60 ${LIMIT:-160m} "$@" 2>&1 | tee "$log" || s=$?
echo $s > "$log.exit"
names() { grep -aoE "TEST_FILE ($1) [^ ]+\.jl" "$log" | sed 's/.* //; s/.*\///' | sort -u; }
# What the runner lists stands before the first file starts; a test of the runner prints such lines of its own later.
sed '/TEST_FILE start/,$d' "$log" | grep -aoE "TEST_FILE queued [^ ]+\.jl" | sed 's/.* //; s/.*\///' | sort -u > "$log.listed"
names 'passed|failed' | comm -12 - "$log.listed" > "$log.ran"; names failed | comm -12 - "$log.listed" > "$log.red"
# The lines at which the checks of each file failed, each with what was checked or thrown, then a tab and what the test printed of its values, and their
# number: what a run of another commit is compared by. Only escapes of the terminal are taken out and nothing is cut, so two different texts stay different,
# also where only an address or the number of a generated name differs.
export LC_ALL=C
awk '{ sub(/\r$/, ""); gsub(/\033\[[0-9;]*[A-Za-z]/, "") }
     function put() { if (at != "") { gsub(/\t/, " ", what); print f "\t" at " | " what "\t" values }; at = what = values = "" }
     function text() { l = $0; sub(/^ +/, "", l); return l }
     / start [^ ]*\.jl$/ && /TEST_FILE start/ { put(); f = $NF; sub(/.*\//, "", f) }
     /(Error During Test|Test Failed) at [^ ]+:[0-9]+/ { put(); match($0, /(Error During Test|Test Failed) at [^ ]+:[0-9]+/); at = substr($0, RSTART, RLENGTH); sub(/ at .*\//, " at ", at); next }
     at == "" { next }
     what == "" { if (/^ *$/ || /Got exception outside of a @test|Test threw exception/) next
         what = text(); next }                                                     # the expression, or the exception of an error outside of a @test
     /^ *(Stacktrace:.*)?$/ { put(); next }
     { values = values (values == "" ? "" : "\\n ") text() }                       # the rest of an expression, what it evaluated to, what was thrown
     END { put() }' "$log" |
    sort | uniq -c | sed 's/^ *\([0-9]*\) \(.*\)$/\2 (\1 times)/' > "$log.at"
# Each file that ran, with every version of Enzyme that this log names.
v=$(grep -aoE '(^|[^A-Za-z_])Enzyme v[0-9][^ ]*' "$log" | sed 's/.*Enzyme v//' | sort -u | paste -sd, -)
awk -v v="${v:-none}" '{ print $0 "\t" v }' "$log.ran" > "$log.enzyme"
echo; echo "VERSIONS $name $(grep -aoE '(Enzyme|DifferentiationInterface|MutatingFunctions) v[0-9.]+[^ ]*' "$log" | sort -u | tr '\n' ' ')"
echo "LISTED $name $(tr '\n' ' ' < "$log.listed")"; echo "RAN $name $(tr '\n' ' ' < "$log.ran")"
echo "NOT RUN $name $(comm -23 "$log.listed" "$log.ran" | tr '\n' ' ')"; echo "RED $name $(tr '\n' ' ' < "$log.red")"
l=$(wc -l < "$log.listed"); r=$(wc -l < "$log.ran"); echo "FILES $name listed $l, ran $r, red $(wc -l < "$log.red"), exit $s"
[ "$l" -gt 0 ] && [ "$l" = "$r" ] && [ "$s" = 0 ]
