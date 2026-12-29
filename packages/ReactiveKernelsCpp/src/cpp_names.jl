# The names a generated C++ function cannot have. The lists are measured: they hold
# what the headers of a generated source declare with glibc and libstdc++, where
# `<cmath>`, `<cstdlib>` and `<string>` bring in much of POSIX. Both runtimes take
# the exception runtime's list, whose headers include all of the portable one's and
# `<cstdio>`. A name that only another C library declares is not here.

# What no declaration can be called: the keywords of C and C++ up to C++20, and
# the types and macros of the headers. A local variable avoids them too.
const _CPP_WORDS = Set{String}(split("""
    alignas alignof and and_eq asm auto bitand bitor bool break case catch char char8_t char16_t char32_t class
    compl concept const consteval constexpr constinit const_cast continue co_await co_return co_yield decltype
    default delete do double dynamic_cast else enum explicit export extern false float for friend goto if inline
    int long mutable namespace new noexcept not not_eq nullptr operator or or_eq private protected public register
    reinterpret_cast requires restrict return short signed sizeof static static_assert static_cast struct switch
    template this thread_local throw true try typedef typeid typename typeof union unsigned using virtual void
    volatile wchar_t while xor xor_eq linux unix main std rk_cpp
    FILE blkcnt64_t blkcnt_t blksize_t caddr_t clock_t clockid_t comparison_fn_t cookie_close_function_t
    cookie_io_functions_t cookie_read_function_t cookie_seek_function_t cookie_write_function_t daddr_t
    dev_t div_t double_t error_t fd_mask fd_set float_t fpos64_t fpos_t fsblkcnt64_t fsblkcnt_t fsfilcnt64_t
    fsfilcnt_t fsid_t gid_t id_t ino64_t ino_t key_t ldiv_t lldiv_t locale_t loff_t long_double_t
    max_align_t mbstate_t mode_t nlink_t off64_t off_t pid_t pthread_t ptrdiff_t quad_t register_t sigset_t
    size_t ssize_t suseconds_t time_t timer_t u_char u_int u_long u_quad_t u_short uid_t uint ulong
    useconds_t ushort va_list wint_t AT_RENAME_EXCHANGE AT_RENAME_NOREPLACE AT_RENAME_WHITEOUT BIG_ENDIAN
    BUFSIZ BYTE_ORDER E2BIG EACCES EADDRINUSE EADDRNOTAVAIL EADV EAFNOSUPPORT EAGAIN EALREADY EBADE EBADF
    EBADFD EBADMSG EBADR EBADRQC EBADSLT EBFONT EBUSY ECANCELED ECHILD ECHRNG ECOMM ECONNABORTED
    ECONNREFUSED ECONNRESET EDEADLK EDEADLOCK EDESTADDRREQ EDOM EDOTDOT EDQUOT EEXIST EFAULT EFBIG EFSBADCRC
    EFSCORRUPTED EHOSTDOWN EHOSTUNREACH EHWPOISON EIDRM EILSEQ EINPROGRESS EINTR EINVAL EIO EISCONN EISDIR
    EISNAM EKEYEXPIRED EKEYREJECTED EKEYREVOKED EL2HLT EL2NSYNC EL3HLT EL3RST ELIBACC ELIBBAD ELIBEXEC
    ELIBMAX ELIBSCN ELNRNG ELOOP EMEDIUMTYPE EMFILE EMLINK EMSGSIZE EMULTIHOP ENAMETOOLONG ENAVAIL ENETDOWN
    ENETRESET ENETUNREACH ENFILE ENOANO ENOBUFS ENOCSI ENODATA ENODEV ENOENT ENOEXEC ENOKEY ENOLCK ENOLINK
    ENOMEDIUM ENOMEM ENOMSG ENONET ENOPKG ENOPROTOOPT ENOSPC ENOSR ENOSTR ENOSYS ENOTBLK ENOTCONN ENOTDIR
    ENOTEMPTY ENOTNAM ENOTRECOVERABLE ENOTSOCK ENOTSUP ENOTTY ENOTUNIQ ENXIO EOF EOPNOTSUPP EOVERFLOW
    EOWNERDEAD EPERM EPFNOSUPPORT EPIPE EPROTO EPROTONOSUPPORT EPROTOTYPE ERANGE EREMCHG EREMOTE EREMOTEIO
    ERESTART ERFKILL EROFS ESHUTDOWN ESOCKTNOSUPPORT ESPIPE ESRCH ESRMNT ESTALE ESTRPIPE ETIME ETIMEDOUT
    ETOOMANYREFS ETXTBSY EUCLEAN EUNATCH EUSERS EWOULDBLOCK EXDEV EXFULL EXIT_FAILURE EXIT_SUCCESS FD_CLR
    FD_ISSET FD_SET FD_SETSIZE FD_ZERO FILENAME_MAX FOPEN_MAX FP_ILOGB0 FP_ILOGBNAN FP_INFINITE
    FP_INT_DOWNWARD FP_INT_TONEAREST FP_INT_TONEARESTFROMZERO FP_INT_TOWARDZERO FP_INT_UPWARD FP_LLOGB0
    FP_LLOGBNAN FP_NAN FP_NORMAL FP_SUBNORMAL FP_ZERO INFINITY LC_ADDRESS LC_ADDRESS_MASK LC_ALL LC_ALL_MASK
    LC_COLLATE LC_COLLATE_MASK LC_CTYPE LC_CTYPE_MASK LC_GLOBAL_LOCALE LC_IDENTIFICATION
    LC_IDENTIFICATION_MASK LC_MEASUREMENT LC_MEASUREMENT_MASK LC_MESSAGES LC_MESSAGES_MASK LC_MONETARY
    LC_MONETARY_MASK LC_NAME LC_NAME_MASK LC_NUMERIC LC_NUMERIC_MASK LC_PAPER LC_PAPER_MASK LC_TELEPHONE
    LC_TELEPHONE_MASK LC_TIME LC_TIME_MASK LITTLE_ENDIAN L_ctermid L_cuserid L_tmpnam MATH_ERREXCEPT
    MATH_ERRNO MAXFLOAT MB_CUR_MAX NAN NFDBITS NULL PDP_ENDIAN P_tmpdir RAND_MAX RENAME_EXCHANGE
    RENAME_NOREPLACE RENAME_WHITEOUT SEEK_CUR SEEK_DATA SEEK_END SEEK_HOLE SEEK_SET TMP_MAX WCONTINUED WEOF
    WEXITED WEXITSTATUS WIFCONTINUED WIFEXITED WIFSIGNALED WIFSTOPPED WNOHANG WNOWAIT WSTOPPED WSTOPSIG
    WTERMSIG WUNTRACED alloca be16toh be32toh be64toh errno htobe16 htobe32 htobe64 htole16 htole32 htole64
    issubnormal le16toh le32toh le64toh math_errhandling offsetof stderr stdin stdout strdupa strndupa
    assert signgam"""))
const _CPP_WORD_FAMILIES = r"""^(?:
    u?int(?:_fast|_least)?(?:8|16|32|64)_t | u?int(?:max|ptr)_t | u_int(?:8|16|32|64)_t | pthread_[a-z]+_t |
    U?INT(?:8|16|32|64|MAX|PTR|_(?:FAST|LEAST)(?:8|16|32|64))_(?:C|MAX|MIN|WIDTH) |
    (?:PTRDIFF|SIZE|SIG_ATOMIC|WCHAR|WINT)_(?:MAX|MIN|WIDTH) |
    M_(?:E|LOG2E|LOG10E|LN2|LN10|PI|PI_2|PI_4|1_PI|2_PI|2_SQRTPI|SQRT2|SQRT1_2)(?:f|l|f(?:32|64)x?|f128)? |
    (?:HUGE_VAL|SNAN)(?:F|L|_?F(?:32X?|64X?|128))?
    )$"""x
_cpp_is_word(name) = name in _CPP_WORDS || occursin(_CPP_WORD_FAMILIES, name)

# The C functions those headers declare. Two `extern "C"` functions of one name are
# one function in C++, so an entry cannot stand beside the library's. A C++ function
# that is not `extern "C"` only adds an overload.
const _CPP_LIBRARY_FUNCTIONS = Set{String}(split("""
    a64l abort abs aligned_alloc arc4random arc4random_buf arc4random_uniform asprintf at_quick_exit atexit
    atof atoi atol atoll basename bcmp bcopy bsearch btowc bzero calloc canonicalize_file_name clearenv
    clearerr clearerr_unlocked ctermid cuserid daddl ddivl dfmal div dmull dprintf drand48 drand48_r drem
    dremf dreml dsqrtl dsubl duplocale ecvt ecvt_r erand48 erand48_r exit explicit_bzero fadd faddl fclose
    fcloseall fcvt fcvt_r fdiv fdivl fdopen feof feof_unlocked ferror ferror_unlocked fflush fflush_unlocked
    ffma ffmal ffs ffsl ffsll fgetc fgetc_unlocked fgetpos fgetpos64 fgets fgets_unlocked fgetwc
    fgetwc_unlocked fgetws fgetws_unlocked fileno fileno_unlocked finite finitef finitel flockfile fmemopen
    fmul fmull fopen fopen64 fopencookie fprintf fputc fputc_unlocked fputs fputs_unlocked fputwc
    fputwc_unlocked fputws fputws_unlocked fread fread_unlocked free free_aligned_sized free_sized
    freelocale freopen freopen64 fscanf fseek fseeko fseeko64 fsetpos fsetpos64 fsqrt fsqrtl fsub fsubl
    ftell ftello ftello64 ftrylockfile funlockfile fwide fwprintf fwrite fwrite_unlocked fwscanf gamma
    gammaf gammal gcvt getc getc_unlocked getchar getchar_unlocked getdelim getenv getline getloadavg getpt
    getsubopt getw getwc getwc_unlocked getwchar getwchar_unlocked grantpt index initstate initstate_r
    isalnum isalnum_l isalpha isalpha_l isascii isblank isblank_l iscanonical iscntrl iscntrl_l isctype
    isdigit isdigit_l isgraph isgraph_l isinff isinfl islower islower_l isnanf isnanl isprint isprint_l
    ispunct ispunct_l issignaling isspace isspace_l isupper isupper_l isxdigit isxdigit_l jrand48 jrand48_r
    l64a labs lcong48 lcong48_r ldiv lgamma_r lgammaf128_r lgammaf32_r lgammaf32x_r lgammaf64_r lgammaf64x_r
    lgammaf_r lgammal_r llabs lldiv localeconv lrand48 lrand48_r malloc mblen mbrlen mbrtowc mbsinit
    mbsnrtowcs mbsrtowcs mbstowcs mbtowc memalignment memccpy memchr memcmp memcpy memfrob memmem memmove
    mempcpy memrchr memset memset_explicit mkdtemp mkostemp mkostemp64 mkostemps mkostemps64 mkstemp
    mkstemp64 mkstemps mkstemps64 mktemp mrand48 mrand48_r newlocale nexttoward nexttowardf nexttowardl
    nrand48 nrand48_r obstack_printf obstack_vprintf on_exit open_memstream open_wmemstream pclose perror
    popen posix_memalign posix_openpt printf program_invocation_name program_invocation_short_name pselect
    ptsname ptsname_r putc putc_unlocked putchar putchar_unlocked putenv puts putw putwc putwc_unlocked
    putwchar putwchar_unlocked qecvt qecvt_r qfcvt qfcvt_r qgcvt qsort qsort_r quick_exit rand rand_r random
    random_r rawmemchr realloc reallocarray realpath remove rename renameat renameat2 rewind rindex rpmatch
    scalb scalbf scalbl scanf secure_getenv seed48 seed48_r select setbuf setbuffer setenv setlinebuf
    setlocale setstate setstate_r setvbuf sigabbrev_np sigdescr_np significand significandf
    significandl snprintf sprintf srand srand48 srand48_r srandom srandom_r sscanf stpcpy stpncpy strcasecmp
    strcasecmp_l strcasestr strcat strchr strchrnul strcmp strcoll strcoll_l strcpy strcspn strdup strerror
    strerror_l strerror_r strerrordesc_np strerrorname_np strfromd strfromf strfromf128 strfromf32
    strfromf32x strfromf64 strfromf64x strfroml strfry strlcat strlcpy strlen strncasecmp strncasecmp_l
    strncat strncmp strncpy strndup strnlen strpbrk strrchr strsep strsignal strspn strstr strtod strtod_l
    strtof strtof128 strtof128_l strtof32 strtof32_l strtof32x strtof32x_l strtof64 strtof64_l strtof64x
    strtof64x_l strtof_l strtok strtok_r strtol strtol_l strtold strtold_l strtoll strtoll_l strtoq strtoul
    strtoul_l strtoull strtoull_l strtouq strverscmp strxfrm strxfrm_l swprintf swscanf system tempnam
    tmpfile tmpfile64 tmpnam tmpnam_r toascii tolower tolower_l toupper toupper_l uabs ulabs ullabs ungetc
    ungetwc unlockpt unsetenv uselocale valloc vasprintf vdprintf vfprintf vfscanf vfwprintf vfwscanf
    vprintf vscanf vsnprintf vsprintf vsscanf vswprintf vswscanf vwprintf vwscanf wcpcpy wcpncpy wcrtomb
    wcscasecmp wcscasecmp_l wcscat wcschr wcschrnul wcscmp wcscoll wcscoll_l wcscpy wcscspn wcsdup wcsftime
    wcsftime_l wcslcat wcslcpy wcslen wcsncasecmp wcsncasecmp_l wcsncat wcsncmp wcsncpy wcsnlen wcsnrtombs
    wcspbrk wcsrchr wcsrtombs wcsspn wcsstr wcstod wcstod_l wcstof wcstof128 wcstof128_l wcstof32 wcstof32_l
    wcstof32x wcstof32x_l wcstof64 wcstof64_l wcstof64x wcstof64x_l wcstof_l wcstok wcstol wcstol_l wcstold
    wcstold_l wcstoll wcstoll_l wcstombs wcstoq wcstoul wcstoul_l wcstoull wcstoull_l wcstouq wcswcs
    wcswidth wcsxfrm wcsxfrm_l wctob wctomb wcwidth wmemchr wmemcmp wmemcpy wmemmove wmempcpy wmemset
    wprintf wscanf _Exit"""))
# These have a variant for each C type, such as `expf` and `expl`.
const _CPP_MATH_FUNCTIONS = Set{String}(split("""
    acos acosh acospi asin asinh asinpi atan atan2 atan2pi atanh atanpi canonicalize cbrt ceil compoundn
    copysign cos cosh cospi erf erfc exp exp10 exp10m1 exp2 exp2m1 expm1 fabs fdim floor fma fmax fmaximum
    fmaximum_mag fmaximum_mag_num fmaximum_num fmaxmag fmin fminimum fminimum_mag fminimum_mag_num
    fminimum_num fminmag fmod frexp fromfp fromfpx getpayload hypot ilogb j0 j1 jn ldexp lgamma llogb llrint
    llround log log10 log10p1 log1p log2 log2p1 logb logp1 lrint lround modf nan nearbyint nextafter
    nextdown nextup pow pown powr remainder remquo rint rootn round roundeven rsqrt scalbln scalbn
    setpayload setpayloadsig sin sincos sinh sinpi sqrt tan tanh tanpi tgamma totalorder totalordermag trunc
    ufromfp ufromfpx y0 y1 yn"""))
const _CPP_MATH_VARIANT = r"^(\w+?)(?:f|l|f(?:32|64)x?|f128)?$"
const _CPP_NARROWING_FUNCTIONS = r"^f(?:32|64)x?(?:add|sub|mul|div|fma|sqrt)f(?:32|64|128)x?$"
# `nanf32x` splits as `nan` and `f32x`, and `erf` as `er` and `f`: both readings count.
_cpp_is_library_function(name) = name in _CPP_LIBRARY_FUNCTIONS || name in _CPP_MATH_FUNCTIONS ||
    match(_CPP_MATH_VARIANT, name)[1] in _CPP_MATH_FUNCTIONS || occursin(_CPP_NARROWING_FUNCTIONS, name)

# The C functions that only some sources see, with the text such a source has:
# Eigen, pocketfft, Boost and CBLAS include `<time.h>`, `<sched.h>` and
# `<pthread.h>`, and Boost `<unistd.h>` and `<libintl.h>` as well.
const _CPP_FEATURE_FUNCTIONS = [
    r"#include <(?:Eigen/|boost/|cblas\.h)|POCKETFFT_HDRONLY_H" => Set{String}(split("""
    asctime asctime_r clock clock_adjtime clock_getcpuclockid clock_getres clock_gettime clock_nanosleep
    clock_settime clone ctime ctime_r difftime dysize getcpu getdate getdate_r gmtime gmtime_r iswalnum
    iswalnum_l iswalpha iswalpha_l iswblank iswblank_l iswcntrl iswcntrl_l iswctype iswctype_l iswdigit
    iswdigit_l iswgraph iswgraph_l iswlower iswlower_l iswprint iswprint_l iswpunct iswpunct_l iswspace
    iswspace_l iswupper iswupper_l iswxdigit iswxdigit_l localtime localtime_r mktime nanosleep
    sched_get_priority_max sched_get_priority_min sched_getaffinity sched_getattr sched_getcpu
    sched_getparam sched_getscheduler sched_rr_get_interval sched_setaffinity sched_setattr sched_setparam
    sched_setscheduler sched_yield setns strftime strftime_l strptime strptime_l time timegm timelocal
    timer_create timer_delete timer_getoverrun timer_gettime timer_settime timespec_get timespec_getres
    towctrans towctrans_l towlower towlower_l towupper towupper_l tzset unshare wctrans wctrans_l wctype
    wctype_l Eigen pocketfft""")),
    r"#include <boost/" => Set{String}(split("""
    access acct alarm bind_textdomain_codeset bindtextdomain brk chdir chown chroot close close_range
    closefrom confstr copy_file_range crypt daemon dcgettext dcngettext dgettext dngettext dup dup2 dup3
    eaccess endusershell euidaccess execl execle execlp execv execve execveat execvp execvpe faccessat
    fchdir fchown fchownat fdatasync fexecve fork fpathconf fsync ftruncate ftruncate64 get_current_dir_name
    getcwd getdomainname getdtablesize getegid getentropy geteuid getgid getgroups gethostid gethostname
    getlogin getlogin_r getopt getpagesize getpass getpgid getpgrp getpid getppid getresgid getresuid getsid
    gettext gettid getuid getusershell getwd group_member isatty lchown link linkat lockf lockf64 lseek
    lseek64 ngettext nice pathconf pause pipe pipe2 pread pread64 profil pwrite pwrite64 read readlink
    readlinkat revoke rmdir sbrk setdomainname setegid seteuid setgid sethostid sethostname setlogin setpgid
    setpgrp setregid setresgid setresuid setreuid setsid setuid setusershell sleep swab symlink symlinkat
    sync syncfs syscall sysconf tcgetpgrp tcsetpgrp textdomain truncate truncate64 ttyname ttyname_r ttyslot
    ualarm unlink unlinkat usleep vfork vhangup write boost"""))]
_cpp_is_feature_function(name, source) = any(_CPP_FEATURE_FUNCTIONS) do (feature, names)
    (name in names || startswith(name, "pthread_")) && occursin(feature, source)
end

# Refuse a name that `cpp_source`'s entry cannot have. `source` is the finished
# source, whose headers settle the names that only some sources lose.
function _cpp_check_entry_name(name, source = "")
    text = String(name)
    occursin(r"^[A-Za-z_][A-Za-z0-9_]*\z", text) || throw(ArgumentError("invalid C++ function name `$text`"))
    owner = _cpp_is_word(text) ? "C++ reserves the word, or its headers define it as a type or a macro" :
        _cpp_is_library_function(text) || _cpp_is_feature_function(text, source) ?
            "the C library or another header of the source already declares it" : return
    throw(ArgumentError("the C++ entry cannot be called `$text`: $owner. Pass another `name`, such as `$(text)_kernel`"))
end
