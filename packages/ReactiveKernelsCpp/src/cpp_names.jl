# The names a generated C++ function cannot have. The lists are measured: a compiler
# was asked about every name in the headers of a generated source, on Linux (glibc
# and libstdc++, GCC 15 and Clang 21), macOS (the SDKs of Xcode 16 and 26) and Windows
# (MinGW-w64, GCC 15). The headers of these systems bring in different parts of POSIX:
# a plain source has `signal` and `time` on macOS and `itoa` on Windows. Every system
# refuses the names of all three, because a source is often compiled on another one.
# Both runtimes take the exception runtime's list, whose headers include all of the
# portable one's and `<cstdio>`. Not here: names that begin with an underscore, which
# C++ reserves and of which MinGW declares 500, and the vector types and the macros
# that only Eigen, Boost, pocketfft or CBLAS bring in, such as `float32x4_t` and
# `BOOST_ASSERT`.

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
    assert signgam
    ARG_MAX BADSIG BC_BASE_MAX BC_DIM_MAX BC_SCALE_MAX BC_STRING_MAX BUS_ADRALN BUS_ADRERR BUS_NOOP
    BUS_OBJERR CAST_USER_ADDR_T CHARCLASS_NAME_MAX CHAR_BIT CHILD_MAX CLD_CONTINUED CLD_DUMPED CLD_EXITED
    CLD_KILLED CLD_NOOP CLD_STOPPED CLD_TRAPPED CLK_TCK CLOCKS_PER_SEC COLL_WEIGHTS_MAX CPUMON_MAKE_FATAL
    DOMAIN EAUTH EBADARCH EBADEXEC EBADMACHO EBADRPC EDEVERR EFTYPE ELAST ENEEDAUTH ENOATTR ENOFILE
    ENOPOLICY ENOTCAPABLE EPROCLIM EPROCUNAVAIL EPROGMISMATCH EPROGUNAVAIL EPWROFF EQFULL EQUIV_CLASS_MAX
    ERPCMISMATCH ESHLIBVERS EXPR_NEST_MAX FD_COPY FOOTPRINT_INTERVAL_RESET FPE_FLTDIV FPE_FLTINV FPE_FLTOVF
    FPE_FLTRES FPE_FLTSUB FPE_FLTUND FPE_INTDIV FPE_INTOVF FPE_NOOP FP_FAST_FMA FP_FAST_FMAF FP_FAST_FMAL
    FP_QNAN FP_SNAN FP_SUPERNORMAL GID_MAX HTONL HTONLL HTONS HUGE ILL_BADSTK ILL_COPROC ILL_ILLADR
    ILL_ILLOPC ILL_ILLOPN ILL_ILLTRP ILL_NOOP ILL_PRVOPC ILL_PRVREG IOV_MAX LC_C_LOCALE LC_ID LC_MAX LC_MIN
    LINE_MAX LINK_MAX LONG_BIT LPLC_ID L_tmpnam_s MAX_CANON MAX_INPUT MB_CUR_MAX_L MB_LEN_MAX MINSIGSTKSZ
    NAME_MAX NBBY NGROUPS_MAX NL_ARGMAX NL_CAT_LOCALE NL_LANGMAX NL_MSGMAX NL_NMAX NL_SETD NL_SETMAX
    NL_TEXTMAX NOMINMAX NSIG NTOHL NTOHLL NTOHS NZERO OFF_MAX OFF_MIN OPEN_MAX OVERFLOW PASS_MAX PATH_MAX
    PIPE_BUF PLOSS POLL_ERR POLL_HUP POLL_IN POLL_MSG POLL_OUT POLL_PRI PRIO_DARWIN_BG PRIO_DARWIN_NONUI
    PRIO_DARWIN_PROCESS PRIO_DARWIN_THREAD PRIO_MAX PRIO_MIN PRIO_PGRP PRIO_PROCESS PRIO_USER P_ALL P_PGID
    P_PID QOS_MIN_RELATIVE_PRIORITY QUAD_MAX QUAD_MIN RENAME_EXCL RENAME_NOFOLLOW_ANY RENAME_RESERVED1
    RENAME_RESOLVE_BENEATH RENAME_SECLUDE RENAME_SWAP RE_DUP_MAX RLIM_INFINITY RLIM_NLIMITS RLIM_SAVED_CUR
    RLIM_SAVED_MAX RU_PROC_RUNS_RESLIDE SA_64REGSET SA_NOCLDSTOP SA_NOCLDWAIT SA_NODEFER SA_ONSTACK
    SA_RESETHAND SA_RESTART SA_SIGINFO SA_USERSPACE_MASK SA_USERTRAMP SCHED_FIFO SCHED_OTHER SCHED_RR
    SEGV_ACCERR SEGV_MAPERR SEGV_NOOP SIGABRT SIGALRM SIGBUS SIGCHLD SIGCONT SIGEMT SIGEV_KEVENT SIGEV_NONE
    SIGEV_SIGNAL SIGEV_THREAD SIGFPE SIGHUP SIGILL SIGINFO SIGINT SIGIO SIGIOT SIGKILL SIGPIPE SIGPROF
    SIGQUIT SIGSEGV SIGSTKSZ SIGSTOP SIGSYS SIGTERM SIGTRAP SIGTSTP SIGTTIN SIGTTOU SIGURG SIGUSR1 SIGUSR2
    SIGVTALRM SIGWINCH SIGXCPU SIGXFSZ SIG_BLOCK SIG_DFL SIG_ERR SIG_HOLD SIG_IGN SIG_SETMASK SIG_UNBLOCK
    SING SIZE_T_MAX SI_ASYNCIO SI_MESGQ SI_QUEUE SI_TIMER SI_USER SSIZE_MAX SS_DISABLE SS_ONSTACK
    STDERR_FILENO STDIN_FILENO STDOUT_FILENO STRUNCATE SV_INTERRUPT SV_NOCLDSTOP SV_NODEFER SV_ONSTACK
    SV_RESETHAND SV_SIGINFO SYS_OPEN TARGET_IPHONE_SIMULATOR TIME_UTC TLOSS TMP_MAX_S TRAP_BRKPT TRAP_TRACE
    UID_MAX UNALIGNED UNDERFLOW UQUAD_MAX USER_ADDR_NULL WAIT_ANY WAIT_MYPGRP WAKEMON_DISABLE WAKEMON_ENABLE
    WAKEMON_GET_PARAMS WAKEMON_MAKE_FATAL WAKEMON_SET_DEFAULTS WCOREDUMP WCOREFLAG
    WIDL_EXPLICIT_AGGREGATE_RETURNS WIN32 WIN64 WINNT WORD_BIT W_EXITCODE W_STOPCODE X_TLOSS
    clearerr_unlocked ct_rune_t daylight environ errno_t feof_unlocked ferror_unlocked fileno_unlocked
    fixpt_t fropen fwopen getc_unlocked getchar_unlocked getdate_err howmany htonl htonll htons idtype_t
    in_addr_t in_port_t isascii iscsym iscsymf mach_port_t malloc_type_id_t malloc_zone_t matherr mcontext_t
    nl_catd nl_item ntohl ntohll ntohs nullptr_t off32_t onexit_t pclose popen program_invocation_name
    program_invocation_short_name pthread_cleanup_pop pthread_cleanup_push pthread_jit_write_callback_t
    pthreadlocinfo pthreadmbcinfo putc_unlocked putchar_unlocked qaddr_t qos_class_t rlim_t rsize_t ru_first
    ru_last rune_t rusage_info_current rusage_info_t sa_handler sa_sigaction segsz_t sig_atomic_t sig_t
    siginfo_t sigmask stack_t suboptarg sv_onstack swblk_t sys_errlist sys_nerr syscall_arg_t threadlocinfo
    timezone toascii tzname ucontext_t va_arg va_copy va_end va_start w_coredump w_retcode w_stopsig
    w_stopval w_termsig wcswcs wctrans_t wctype_t wpopen"""))
const _CPP_WORD_FAMILIES = r"""^(?:
    u?int(?:_fast|_least)?(?:8|16|32|64)_t | u?int(?:max|ptr)_t | u_int(?:8|16|32|64)_t | pthread_[a-z]+_t |
    U?INT(?:8|16|32|64|MAX|PTR|_(?:FAST|LEAST)(?:8|16|32|64))_(?:C|MAX|MIN|WIDTH) |
    (?:PTRDIFF|SIZE|SIG_ATOMIC|WCHAR|WINT)_(?:MAX|MIN|WIDTH) |
    M_(?:E|LOG2E|LOG10E|LN2|LN10|PI|PI_2|PI_4|1_PI|2_PI|2_SQRTPI|SQRT2|SQRT1_2)(?:f|l|f(?:32|64)x?|f128)? |
    (?:HUGE_VAL|SNAN)(?:F|L|_?F(?:32X?|64X?|128))? |
    [SU]?(?:CHAR|SHRT|INT|LONG|LLONG|LONG_LONG)_(?:MAX|MIN) | ATOMIC_[A-Z0-9_]+_(?:LOCK_FREE|INIT) |
    CLOCK_(?:MONOTONIC|REALTIME|UPTIME|PROCESS_CPUTIME|THREAD_CPUTIME)[A-Z_]* |
    (?:PTHREAD|RLIMIT|RUSAGE|IOPOL|QOS_CLASS|TARGET_OS|MINGW)_[A-Z0-9_]+ | MAC_OS_(?:X_)?VERSION_[0-9_]+ |
    DUMMY(?:STRUCT|UNION)NAME[0-9]* | user_[a-z]+_t
    )$"""x
_cpp_is_word(name) = name in _CPP_WORDS || occursin(_CPP_WORD_FAMILIES, name)

# The C functions those headers declare. Two `extern "C"` functions of one name are
# one function in C++, so an entry cannot stand beside the library's. A C++ function
# that is not `extern "C"` only adds an overload.
const _CPP_LIBRARY_FUNCTIONS = Set{String}(split("""
    _Exit a64l abort abs aligned_alloc arc4random arc4random_addrandom arc4random_buf arc4random_stir
    arc4random_uniform asctime asctime_r asprintf asprintf_l at_quick_exit atexit atexit_b atof atof_l
    atoi atoi_l atol atol_l atoll atoll_l basename bcmp bcopy bsearch bsearch_b bsearch_s btowc btowc_l
    bzero calloc canonicalize_file_name catclose catgets catopen cgetcap cgetclose cgetent cgetfirst
    cgetmatch cgetnext cgetnum cgetset cgetstr cgetustr clearenv clearerr clearerr_s clock clock_getres
    clock_gettime clock_gettime_nsec_np clock_settime ctermid ctermid_r ctime ctime_r cuserid daddl daemon
    ddivl devname devname_r dfmal difftime div dmull dprintf dprintf_l drand48 drand48_r drem dremf dreml
    dsqrtl dsubl duplocale ecvt ecvt_r erand48 erand48_r exit explicit_bzero fadd faddl fclose fcloseall
    fcvt fcvt_r fdiv fdivl fdopen feof ferror fflush fflush_unlocked ffma ffmal ffs ffsl ffsll fgetc
    fgetc_unlocked fgetchar fgetln fgetpos fgetpos64 fgets fgets_unlocked fgetwc fgetwc_l fgetwc_unlocked
    fgetwln fgetwln_l fgetws fgetws_l fgetws_unlocked fileno finite finitef finitel flockfile fls flsl
    flsll flushall fmemopen fmtcheck fmul fmull fopen fopen64 fopen_s fopencookie fprintf fprintf_l
    fprintf_s fpurge fputc fputc_unlocked fputchar fputs fputs_unlocked fputwc fputwc_l fputwc_unlocked
    fputws fputws_l fputws_unlocked fread fread_s fread_unlocked free free_aligned_sized free_sized
    freelocale freopen freopen64 freopen_s fscanf fscanf_l fscanf_s fseek fseeko fseeko64 fsetpos
    fsetpos64 fsqrt fsqrtl fsub fsubl ftell ftello ftello64 ftrylockfile funlockfile funopen fwide
    fwprintf fwprintf_l fwprintf_s fwrite fwrite_unlocked fwscanf fwscanf_l fwscanf_s gamma gammaf gammal
    gcvt getbsize getc getchar getdate getdelim getenv getenv_s getiopolicy_np getline getloadavg
    getpriority getprogname getpt getrlimit getrusage gets gets_s getsubopt getw getwc getwc_l
    getwc_unlocked getwchar getwchar_l getwchar_unlocked gmtime gmtime_r grantpt heapsort heapsort_b index
    initstate initstate_r is_wctype isalnum isalnum_l isalpha isalpha_l isblank isblank_l iscanonical
    iscntrl iscntrl_l isctype isdigit isdigit_l isgraph isgraph_l isinff isinfl isleadbyte islower
    islower_l isnanf isnanl isprint isprint_l ispunct ispunct_l issignaling isspace isspace_l isupper
    isupper_l iswalnum iswalpha iswascii iswblank iswcntrl iswctype iswdigit iswgraph iswlower iswprint
    iswpunct iswspace iswupper iswxdigit isxdigit isxdigit_l itoa jrand48 jrand48_r l64a labs lcong48
    lcong48_r ldiv lgamma_r lgammaf128_r lgammaf32_r lgammaf32x_r lgammaf64_r lgammaf64x_r lgammaf_r
    lgammal_r llabs lldiv localeconv localeconv_l localtime localtime_r lrand48 lrand48_r ltoa malloc
    malloc_type_aligned_alloc malloc_type_calloc malloc_type_free malloc_type_malloc
    malloc_type_posix_memalign malloc_type_realloc malloc_type_valloc malloc_type_zone_calloc
    malloc_type_zone_free malloc_type_zone_malloc malloc_type_zone_memalign malloc_type_zone_realloc
    malloc_type_zone_valloc mblen mblen_l mbrlen mbrlen_l mbrtowc mbrtowc_l mbsinit mbsinit_l mbsnrtowcs
    mbsnrtowcs_l mbsrtowcs mbsrtowcs_l mbsrtowcs_s mbstowcs mbstowcs_l mbstowcs_s mbtowc mbtowc_l
    memalignment memccpy memchr memcmp memcpy memcpy_s memfrob memicmp memmem memmove memmove_s mempcpy
    memrchr memset memset_explicit memset_pattern16 memset_pattern4 memset_pattern8 mergesort mergesort_b
    mkdtemp mkostemp mkostemp64 mkostemps mkostemps64 mkstemp mkstemp64 mkstemps mkstemps64 mktemp mktime
    mrand48 mrand48_r nanosleep newlocale nexttoward nexttowardf nexttowardl nextwctype nextwctype_l
    nrand48 nrand48_r obstack_printf obstack_vprintf on_exit onexit open_memstream open_wmemstream perror
    posix2time posix_memalign posix_openpt printf printf_l printf_s pselect psort psort_b psort_r ptsname
    ptsname_r putc putchar putenv puts putw putwc putwc_l putwc_unlocked putwchar putwchar_l
    putwchar_unlocked qecvt qecvt_r qfcvt qfcvt_r qgcvt qos_class_main qos_class_self qsort qsort_b
    qsort_r qsort_s querylocale quick_exit radixsort rand rand_r random random_r rawmemchr realloc
    reallocarray reallocf realpath remove rename renameat renameat2 renameatx_np renamex_np rewind rindex
    rmtmp rpmatch scalb scalbf scalbl scanf scanf_l scanf_s sched_get_priority_max sched_get_priority_min
    sched_yield secure_getenv seed48 seed48_r select setbuf setbuffer setenv setiopolicy_np setkey
    setlinebuf setlocale setpriority setprogname setrlimit setstate setstate_r setvbuf sigabbrev_np
    sigdescr_np signal significand significandf significandl snprintf snprintf_l snwprintf sprintf
    sprintf_l sprintf_s sradixsort srand srand48 srand48_r sranddev srandom srandom_r srandomdev sscanf
    sscanf_l sscanf_s stpcpy stpncpy strcasecmp strcasecmp_l strcasestr strcasestr_l strcat strcat_s
    strchr strchrnul strcmp strcmpi strcoll strcoll_l strcpy strcpy_s strcspn strdup strerror strerror_l
    strerror_r strerror_s strerrordesc_np strerrorname_np strfromd strfromf strfromf128 strfromf32
    strfromf32x strfromf64 strfromf64x strfroml strfry strftime strftime_l stricmp strlcat strlcpy strlen
    strlwr strlwr_l strmode strncasecmp strncasecmp_l strncat strncat_s strncmp strncpy strncpy_s strndup
    strnicmp strnlen strnlen_s strnset strnstr strpbrk strptime strptime_l strrchr strrev strsep strset
    strsignal strsignal_r strspn strstr strtod strtod_l strtof strtof128 strtof128_l strtof32 strtof32_l
    strtof32x strtof32x_l strtof64 strtof64_l strtof64x strtof64x_l strtof_l strtok strtok_r strtok_s
    strtol strtol_l strtold strtold_l strtoll strtoll_l strtonum strtoq strtoq_l strtoul strtoul_l
    strtoull strtoull_l strtouq strtouq_l strupr strverscmp strxfrm strxfrm_l swab swprintf swprintf_l
    swprintf_s swscanf swscanf_l swscanf_s system tempnam time time2posix timegm timelocal timespec_get
    timingsafe_bcmp tmpfile tmpfile64 tmpfile_s tmpnam tmpnam_r tmpnam_s tolower tolower_l toupper
    toupper_l towctrans towctrans_l towlower towupper tzset tzsetwall uabs ulabs ullabs ultoa ungetc
    ungetwc ungetwc_l unlink unlockpt unsetenv uselocale valloc vasprintf vasprintf_l vdprintf vdprintf_l
    vfprintf vfprintf_l vfprintf_s vfscanf vfscanf_l vfscanf_s vfwprintf vfwprintf_l vfwprintf_s vfwscanf
    vfwscanf_l vfwscanf_s vprintf vprintf_l vprintf_s vscanf vscanf_l vscanf_s vsnprintf vsnprintf_l
    vsnprintf_s vsnwprintf vsprintf vsprintf_l vsprintf_s vsscanf vsscanf_l vsscanf_s vswprintf
    vswprintf_l vswprintf_s vswscanf vswscanf_l vswscanf_s vwprintf vwprintf_l vwprintf_s vwscanf
    vwscanf_l vwscanf_s wait wait3 wait4 waitid waitpid wcpcpy wcpncpy wcrtomb wcrtomb_l wcrtomb_s
    wcscasecmp wcscasecmp_l wcscat wcscat_s wcschr wcschrnul wcscmp wcscoll wcscoll_l wcscpy wcscpy_s
    wcscspn wcsdup wcsftime wcsftime_l wcsicmp wcsicoll wcslcat wcslcpy wcslen wcslwr wcsncasecmp
    wcsncasecmp_l wcsncat wcsncat_s wcsncmp wcsncpy wcsncpy_s wcsnicmp wcsnlen wcsnlen_s wcsnrtombs
    wcsnrtombs_l wcsnset wcspbrk wcsrchr wcsrev wcsrtombs wcsrtombs_l wcsrtombs_s wcsset wcsspn wcsstr
    wcstod wcstod_l wcstof wcstof128 wcstof128_l wcstof32 wcstof32_l wcstof32x wcstof32x_l wcstof64
    wcstof64_l wcstof64x wcstof64x_l wcstof_l wcstok wcstok_s wcstol wcstol_l wcstold wcstold_l wcstoll
    wcstoll_l wcstombs wcstombs_l wcstombs_s wcstoq wcstoul wcstoul_l wcstoull wcstoull_l wcstouq wcsupr
    wcswidth wcswidth_l wcsxfrm wcsxfrm_l wctob wctob_l wctomb wctomb_l wctomb_s wctrans wctrans_l wctype
    wctype_l wcwidth wcwidth_l wmemchr wmemcmp wmemcpy wmemcpy_s wmemmove wmemmove_s wmempcpy wmemset
    wprintf wprintf_l wprintf_s wscanf wscanf_l wscanf_s"""))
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
    match(_CPP_MATH_VARIANT, name)[1] in _CPP_MATH_FUNCTIONS || occursin(_CPP_NARROWING_FUNCTIONS, name) ||
    startswith(name, "pthread_")

# The C functions that only some sources see, with the text such a source has:
# Eigen, pocketfft, Boost and CBLAS include `<time.h>`, `<sched.h>` and
# `<pthread.h>`, which on Windows brings in `<process.h>`. Boost includes
# `<unistd.h>` and `<libintl.h>` as well.
const _CPP_FEATURE_FUNCTIONS = [
    r"#include <(?:Eigen/|boost/|cblas\.h)|POCKETFFT_HDRONLY_H" => Set{String}(split("""
    Eigen asctime_s clock_adjtime clock_getcpuclockid clock_getres32 clock_getres64 clock_gettime32
    clock_gettime64 clock_nanosleep clock_nanosleep32 clock_nanosleep64 clock_settime32 clock_settime64
    clone cpu_set_t ctime_s cwait dysize execl execle execlp execlpe execv execve execvp execvpe ftime
    getcpu getdate_r getpid gmtime_s iswalnum_l iswalpha_l iswblank_l iswcntrl_l iswctype_l iswdigit_l
    iswgraph_l iswlower_l iswprint_l iswpunct_l iswspace_l iswupper_l iswxdigit_l localtime_s
    mingw_gettimeofday nanosleep32 nanosleep64 pocketfft raise sched_getaffinity sched_getattr
    sched_getcpu sched_getparam sched_getscheduler sched_priority sched_rr_get_interval sched_setaffinity
    sched_setattr sched_setparam sched_setscheduler setns spawnl spawnle spawnlp spawnlpe spawnv spawnve
    spawnvp spawnvpe timer_create timer_delete timer_getoverrun timer_gettime timer_settime timerclear
    timercmp timerisset timespec_getres towlower_l towupper_l unshare""")),
    r"#include <boost/" => Set{String}(split("""
    access accessx_np acct add_profil alarm bind_textdomain_codeset bindtextdomain boost brk chdir chown
    chroot close close_range closefrom confstr copy_file_range crypt dcgettext dcngettext dgettext
    disable_type_check dngettext dup dup2 dup3 eaccess encrypt endusershell euidaccess exchangedata execvP
    execveat faccessat fchdir fchown fchownat fdatasync fexecve fflagstostr ffsctl fgetattrlist fork
    fpathconf freadlink fsctl fsetattrlist fsync fsync_volume_np ftruncate ftruncate64
    get_current_dir_name getattrlist getattrlistat getattrlistbulk getcwd getdirentriesattr getdomainname
    getdtablesize getegid getentropy geteuid getgid getgrouplist getgroups gethostid gethostname
    gethostuuid getlogin getlogin_r getmode getopt getpagesize getpass getpeereid getpgid getpgrp getppid
    getresgid getresuid getsgroups_np getsid gettext gettid getuid getusershell getwd getwgroups_np
    group_member has_value_type initgroups iruserok iruserok_sa isatty issetugid lchown link linkat lockf
    lockf64 lseek lseek64 mkdtempat_np mknod mkostempsat_np mkpath_np mkpathat_np mkstemp_dprotected_np
    mkstempsat_np mpl mpl_ nfssvc ngettext nice optarg opterr optind optopt optreset pathconf pause pipe
    pipe2 pread pread64 profil pwrite pwrite64 rcmd rcmd_af read readlink readlinkat reboot revoke rmdir
    rresvport rresvport_af ruserok sbrk searchfs setattrlist setattrlistat setdomainname setegid seteuid
    setgid setgroups sethostid sethostname setlogin setmode setpgid setpgrp setregid setresgid setresuid
    setreuid setrgid setruid setsgroups_np setsid setuid setusershell setwgroups_np sleep strtofflags
    swapon symlink symlinkat sync sync_volume_np syncfs syscall sysconf tcgetpgrp tcsetpgrp textdomain
    truncate truncate64 ttyname ttyname_r ttyslot ualarm undelete unlinkat unwhiteout usleep uuid_t vfork
    vhangup write"""))]
_cpp_is_feature_function(name, source) = any(_CPP_FEATURE_FUNCTIONS) do (feature, names)
    name in names && occursin(feature, source)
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
