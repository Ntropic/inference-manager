_inference_manager()
{
    local cur prefix joined i count
    local -a words
    cur=${COMP_LINE:0:COMP_POINT}
    cur=${cur##* }
    words=("${COMP_WORDS[@]:1:$COMP_CWORD}")
    joined=
    count=0
    for ((i = ${#words[@]} - 1; i >= 0; i--)); do
        joined=${words[i]}$joined
        ((count++))
        [[ $joined == "$cur" ]] && break
    done
    if [[ $joined == "$cur" && $count -gt 1 ]]; then
        words=("${words[@]:0:${#words[@]}-count}" "$cur")
    fi
    mapfile -t COMPREPLY < <(inference-manager __complete "${words[@]}" 2>/dev/null)
    if [[ $cur == *:* ]]; then
        prefix=${cur%:*}:
        COMPREPLY=("${COMPREPLY[@]#"$prefix"}")
    fi
    (( ${#COMPREPLY[@]} > 1 )) && compopt -o nospace 2>/dev/null
}

complete -F _inference_manager inference-manager
