_vllm_control()
{
    local cur command start i
    cur=${COMP_LINE:0:COMP_POINT}
    cur=${cur##* }
    command=${COMP_WORDS[1]}

    if (( COMP_CWORD == 1 )); then
        COMPREPLY=($(compgen -W 'ls current completion unload add load pull rm overhead eval profile benchmark' -- "$cur"))
        return
    fi

    if [[ $command == completion && $COMP_CWORD == 2 ]]; then
        COMPREPLY=($(compgen -W bash -- "$cur"))
        return
    fi
    if [[ $command == eval && $COMP_CWORD == 2 ]]; then
        COMPREPLY=($(compgen -W 'livecodebench terminal-bench' -- "$cur"))
        return
    fi

    case $command in
        load|rm)
            (( COMP_CWORD == 2 )) || return
            start=2
            ;;
        pull|benchmark|profile)
            start=2
            ;;
        eval)
            [[ ${COMP_WORDS[2]} == livecodebench || ${COMP_WORDS[2]} == terminal-bench ]] || return
            start=3
            ;;
        *)
            return
            ;;
    esac

    for ((i = start; i < COMP_CWORD; i++)); do
        [[ ${COMP_WORDS[i]} == -* ]] && return
    done
    COMPREPLY=($(compgen -W "$("${COMP_WORDS[0]}" __complete-models 2>/dev/null)" -- "$cur"))
}

complete -F _vllm_control vllm-control
