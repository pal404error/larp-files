# bash completion for larp. Install to a bash-completion directory, e.g.:
#   cp completions/larp.bash ~/.local/share/bash-completion/completions/larp
# then restart the shell.
_larp() {
  local cur prev cmds
  COMPREPLY=()
  cur="${COMP_WORDS[COMP_CWORD]}"
  prev="${COMP_WORDS[COMP_CWORD-1]}"
  cmds="append list dump get forget search recall compact import import-md export stats init verify repair mcp index"
  case "$prev" in
    --file) COMPREPLY=( $(compgen -f -- "$cur") ); return 0 ;;
    --type) COMPREPLY=( $(compgen -W "fact preference episode correction" -- "$cur") ); return 0 ;;
    import|import-md) COMPREPLY=( $(compgen -f -- "$cur") ); return 0 ;;
    larp) COMPREPLY=( $(compgen -W "$cmds --file --version -V" -- "$cur") ); return 0 ;;
    append) COMPREPLY=( $(compgen -W "--type --salience --ttl --supersedes --file" -- "$cur") ); return 0 ;;
    recall) COMPREPLY=( $(compgen -W "--max-tokens --semantic --tag --type --max-record-chars --file" -- "$cur") ); return 0 ;;
    search) COMPREPLY=( $(compgen -W "--semantic --tag --type --file" -- "$cur") ); return 0 ;;
    index) COMPREPLY=( $(compgen -W "--force --file" -- "$cur") ); return 0 ;;
    export) COMPREPLY=( $(compgen -W "--live --file" -- "$cur") ); return 0 ;;
    init) COMPREPLY=( $(compgen -W "--client --file" -- "$cur") ); return 0 ;;
    import-md) COMPREPLY=( $(compgen -W "--type --file" -- "$cur") ); return 0 ;;
    list|dump|get|forget|compact|stats|verify|repair|mcp) COMPREPLY=( $(compgen -W "--file" -- "$cur") ); return 0 ;;
  esac
  return 0
}
complete -F _larp larp
