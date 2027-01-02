"""Static shell completion scripts for the zeta CLI."""

from __future__ import annotations

_INSTALL_COMMENT = "# install: zeta completion {shell} > {destination}\n"


def zsh_script() -> str:
    return (
        _INSTALL_COMMENT.format(shell="zsh", destination="~/.zsh/completions/_zeta")
        + r"""#compdef zeta

_zeta() {
    local context state line command_index command_name token
    local -a commands session_verbs project_verbs project_index_verbs mcp_verbs original_words
    typeset -A opt_args
    commands=(login accounts decisions fleet web serve subscription-proxy session project inbox usage mcp otel stalls storage-format upgrade remote relay resident completion)
    session_verbs=(list rename delete export stats push pull scrub)
    project_verbs=(create init discover list show memory index)
    project_index_verbs=(status rebuild search)
    mcp_verbs=(add list show remove enable disable test login logout trust untrust)
    original_words=("${words[@]}")
    command_index=2
    command_name=''
    while (( command_index <= $#original_words )); do
        token=$original_words[command_index]
        case $token in
            --provider|--model|--profile|--model-class|--resume|--role|--token-budget|--tools|--disallowed-tools|--max-turns|--format|--system-prompt|--append-system-prompt|-p|--print)
                (( command_index += 2 ))
                ;;
            --provider=*|--model=*|--profile=*|--model-class=*|--resume=*|--role=*|--token-budget=*|--tools=*|--disallowed-tools=*|--max-turns=*|--format=*|--system-prompt=*|--append-system-prompt=*|-p*)
                (( command_index++ ))
                ;;
            --)
                (( command_index++ ))
                command_name=${original_words[command_index]}
                break
                ;;
            -*)
                (( command_index++ ))
                ;;
            *)
                command_name=$token
                break
                ;;
        esac
    done
    _arguments -C \
        '(-h --help)'{-h,--help}'[show help]' \
        '(-c --continue --resume --role --no-session)'{-c,--continue}'[resume the most recent session]' \
        '(-c --continue --resume --role --no-session)--resume=[resume a session]:session id:' \
        '(-c --continue --resume --role --no-session)--role=[host a durable role]:role name or id:' \
        '(-c --continue --resume --role --no-session)--no-session[run without persistence]' \
        '--new[with --role: start the role on a fresh root]' \
        '--provider=[completion provider]:provider:(claude codex ollama openai)' \
        '--model=[provider model override]:model:' \
        '--profile=[agent profile for a new session]:profile:' \
        '--model-class=[model class for a new session]:model class:' \
        '--force-provider[allow provider or model overrides during resume]' \
        '--verbose[show raw stream events]' \
        '--yolo[auto-approve every tool call]' \
        '--no-yolo[force prompts even when settings enable yolo]' \
        '--auto-memory[enable automatic project memory]' \
        '--no-auto-memory[disable automatic project memory]' \
        '--token-budget=[context token budget]:tokens:' \
        '--tools=[tool allowlist]:pattern list:' \
        '--disallowed-tools=[tool denylist]:pattern list:' \
        '--require-tools[fail when exact allowlisted tools are unavailable]' \
        '--allow-hooks[run trusted hooks in restricted sessions]' \
        '--max-turns=[tool-use loop turn cap]:turns:' \
        '(-p --print)'{-p,--print}'[run one headless turn]:prompt:' \
        '--format=[headless output format]:format:(text json)' \
        '--system-prompt=[replace the built-in system prompt]:text or @file:' \
        '--append-system-prompt=[append to the default system prompt]:text or @file:' \
        '1:command:->command' \
        '*::argument:->argument'

    case $state in
        command)
            _describe 'command' commands
            ;;
        argument)
            case $command_name in
                login)
                    _arguments '--account=[account name]:account:' '--replace[replace existing account]' '--profile=[OpenAI endpoint profile]:profile:' '--paste[import API key without echo]' '1:provider:(anthropic codex openai)'
                    ;;
                accounts)
                    _arguments '--json[print JSON]' '--refresh[refresh credentials for status]' '--replace[replace existing account]' '--profile=[OpenAI endpoint profile]:profile:' '--paste[import API key without echo]' '1:action:(default login logout refresh rename status)' '2:account or provider:' '3:new label:'
                    ;;
                decisions)
                    _arguments '--account=[Codex account name]:account:' '--input=[input text file]:file:_files' '--questions=[JSON question array]:file:_files' '*--question=[JSON question object]:JSON:'
                    ;;
                fleet)
                    case ${original_words[command_index+1]} in
                        watch-ci) _arguments '1:action:(watch-ci)' '--repo=[GitHub repository]:owner/repo:' '--pr=[pull request number]:number:' '--root=[root session ID]:session id:' '--child=[child instance ID]:child id:' '--head=[expected commit SHA]:sha:' '--poll-seconds=[seconds between polls]:seconds:' '--rate-limit-seconds=[minimum rate-limit backoff]:seconds:' '--deadline-minutes=[maximum watch duration]:minutes:' ;;
                        *) _arguments '1:action:(watch-ci)' ;;
                    esac
                    ;;
                web)
                    case ${original_words[command_index+1]} in
                        uninstall) _arguments '1:action:(uninstall)' '--tailscale[also remove the tailscale serve mapping]' ;;
                        *) _arguments '1:action:(install status uninstall)' ;;
                    esac
                    ;;
                serve)
                    case ${original_words[command_index+1]} in
                        devices) _arguments '--all[revoke every device]' '1:action:(pair list revoke)' '2:device id:' ;;
                        *) _arguments '--socket=[Unix socket path]:path:' '--port=[localhost TCP port]:port:' '--ws=[WebSocket port]:port:' '--web[host the web app on the loopback WebSocket listener]' '--web-origin=[private HTTPS reverse-proxy origin]:URL:' '--ws-discovery=[WebSocket discovery path]:path:' '*--ws-origin=[allowed browser origin]:URL:' '--provider=[completion provider]:provider:(claude codex ollama openai)' '--model=[provider model]:model:' '--cwd=[working directory]:directory:_directories' '--read-scope=[stored-session read scope]:scope:(launch home)' '--approval-reconnect-grace=[approval reconnect grace]:seconds:' '--tools=[tool allowlist]:pattern list:' '--disallowed-tools=[tool denylist]:pattern list:' '--require-tools[fail when exact allowlisted tools are unavailable]' '--allow-hooks[run trusted hooks in restricted sessions]' '--auto-memory[enable automatic project memory]' '--no-auto-memory[disable automatic project memory]' '1:subcommand:(devices)' ;;
                    esac
                    ;;
                subscription-proxy)
                    _arguments '--port=[localhost TCP port]:port:'
                    ;;
                usage)
                    _arguments '--since=[window such as 7d]:window:' '--by=[group]:group:(session model project)' '--json[print JSON]'
                    ;;
                stalls)
                    _arguments '--top=[top stacks]:count:' '--json[print JSON]'
                    ;;
                storage-format)
                    _arguments '1:action:(advance)' '--expected-epoch=[current writer epoch]:epoch:' '--target-epoch=[new writer epoch]:epoch:'
                    ;;
                upgrade)
                    case ${original_words[command_index+1]} in
                        plan|status) _arguments '1:action:(plan status)' '--json[print JSON]' ;;
                        apply) _arguments '1:action:(apply)' '--target=[reviewed target commit]:sha:' ;;
                        *) _arguments '1:action:(plan apply status)' ;;
                    esac
                    ;;
                remote)
                    _arguments '1:action:(update)' '2:host:'
                    ;;
                relay)
                    case ${original_words[command_index+1]} in
                        enroll) _arguments '--server=[relay HTTPS origin]:origin:' '--machine=[machine slug]:slug:' '--replace[replace stored credential]' ;;
                        *) _arguments '1:action:(enroll)' ;;
                    esac
                    ;;
                resident)
                    case ${original_words[command_index+1]} in
                        run) _arguments '1:action:(run)' '--session=[exact 32-hex session id]:session id:' '--project=[exact project id]:project id:' ;;
                        health) _arguments '1:action:(health)' '--session=[exact 32-hex session id]:session id:' ;;
                        *) _arguments '1:action:(run health)' ;;
                    esac
                    ;;
                completion)
                    _arguments '1:shell:(zsh bash)'
                    ;;
                session)
                    case ${original_words[command_index+1]} in
                        list) _arguments '--retention-dry-run[list sessions retention would delete now]' '--query=[filter sessions by title, preview, cwd, or id prefix]:text:' ;;
                        rename) _arguments '1:session id:' '2:display name:' ;;
                        delete) _arguments '--force[skip confirmation]' '1:session id:' ;;
                        export) _arguments '--out=[output file]:file:_files' '1:session id:' ;;
                        stats) _arguments '--json[print JSON]' '1:session id:' ;;
                        push) _arguments '--force[replace divergent remote state]' '--remote-home=[remote ZETA_HOME]:directory:' '1:host:' '2:session id:' ;;
                        pull) _arguments '--force[replace divergent local state]' '--remote-home=[remote ZETA_HOME]:directory:' '--cwd=[mapped working directory]:directory:_directories' '1:host:' '2:session id:' ;;
                        *) _describe 'verb' session_verbs ;;
                    esac
                    ;;
                project)
                    case ${original_words[command_index+1]} in
                        create) _arguments '--scope=[project scope]:scope:' '--canonical-integration-root=[directory]:directory:_directories' '--memory-profile=[entry-memory profile]:profile:(zeta messaging)' '1:name:' ;;
                        init) _arguments '--name=[project name]:name:' '--scope=[project scope]:scope:' '--memory-profile=[entry-memory profile]:profile:(zeta messaging)' '1:directory:_directories' ;;
                        discover) _arguments '1:directory:_directories' ;;
                        memory) _arguments '--project=[project for sync]:project:' '--remote-home=[remote ZETA_HOME]:directory:' '--accept=[conflict side]:side:(local remote)' '--map-kind=[map removed kind]:mapping:' '--resolve-kind=[resolve removed kind]:kind:' '--reason=[resolve reason]:text:' '1:project or push/pull/resolve:' '2:remote host or action:(migrate rollback finalize schema)' '--set=[memory file]:file:' '2:content:' '--from-file=[memory file]:file:' '2:path:_files' ;;
                        index) _arguments '1:project:' '2:action:(status rebuild search)' '--limit=[result limit]:count:' '*:query:' ;;
                        show) _arguments '1:project:' ;;
                        list) _message 'no arguments' ;;
                        *) _describe 'verb' project_verbs ;;
                    esac
                    ;;
                inbox)
                    case ${original_words[command_index+1]} in
                        maintain)
                            case ${original_words[command_index+2]} in
                                preview) _arguments '--project=[project name or ID]:project:' '--offset=[first row of the page]:row:' ;;
                                apply) _arguments '--project=[project name or ID]:project:' '--action=[retirement action]:action:(retire-exact discard-info)' '--reason=[why the rows are retired]:text:' '--retired-session=[gone session every row is addressed to]:session:' '*:ID=TOKEN:' ;;
                                *) _arguments '1:step:(preview apply)' ;;
                            esac
                            ;;
                        *) _arguments '--project=[project name or ID]:project:' '1:action:(maintain)' ;;
                    esac
                    ;;
                otel)
                    case ${original_words[command_index+1]} in
                        receiver) _arguments '--idle-exit[exit after 15 idle minutes]' ;;
                        reclaim) _message 'no arguments' ;;
                        *) _arguments '1:action:(receiver reclaim)' ;;
                    esac
                    ;;
                mcp)
                    case ${original_words[command_index+1]} in
                        add) _arguments '--scope=[configuration scope]:scope:(user project)' '--url=[HTTP server URL]:URL:' '--oauth[use OAuth]' '*--env=[environment reference]:KEY=VALUE:' '*--header=[HTTP header reference]:HEADER=VALUE:' '1:name:' '*:server command:' ;;
                        list) _arguments '--scope=[configuration scope]:scope:(user project effective)' '--json[emit JSON]' ;;
                        show) _arguments '--scope=[configuration scope]:scope:(user project effective)' '--json[emit JSON]' '1:name:' ;;
                        remove|enable|disable) _arguments '--scope=[configuration scope]:scope:(user project)' '1:name:' ;;
                        test) _arguments '--scope=[configuration scope]:scope:(user project effective)' '1:name:' ;;
                        login) _arguments '--scope=[configuration scope]:scope:(user project effective)' '--no-browser[print URL and paste callback]' '1:name:' ;;
                        logout) _arguments '--scope=[configuration scope]:scope:(user project effective)' '1:name:' ;;
                        trust|untrust) _arguments '1:name:' ;;
                        *) _describe 'verb' mcp_verbs ;;
                    esac
                    ;;
            esac
            ;;
    esac
}

compdef _zeta zeta
"""
    )


def bash_script() -> str:
    return (
        _INSTALL_COMMENT.format(
            shell="bash", destination="~/.local/share/bash-completion/completions/zeta"
        )
        + r"""_zeta_completions() {
    local cur command verb token
    local command_index=0 index=1
    cur="${COMP_WORDS[COMP_CWORD]}"
    command=""
    verb=""
    while (( index < COMP_CWORD )); do
        token="${COMP_WORDS[index]}"
        case "$token" in
            --provider|--model|--profile|--model-class|--resume|--role|--token-budget|--tools|--disallowed-tools|--max-turns|--format|--system-prompt|--append-system-prompt|--socket|--port|--ws|--web-origin|--ws-discovery|--ws-origin|--cwd|--read-scope|--approval-reconnect-grace|-p|--print)
                if [[ "${COMP_WORDS[index+1]:-}" == "=" ]]; then
                    (( index += 3 ))
                else
                    (( index += 2 ))
                fi
                ;;
            --provider=*|--model=*|--profile=*|--model-class=*|--resume=*|--role=*|--token-budget=*|--tools=*|--disallowed-tools=*|--max-turns=*|--format=*|--system-prompt=*|--append-system-prompt=*|--socket=*|--port=*|--ws=*|--web-origin=*|--ws-discovery=*|--ws-origin=*|--cwd=*|--read-scope=*|--approval-reconnect-grace=*|-p*)
                (( index++ ))
                ;;
            --)
                (( index++ ))
                if (( index < COMP_CWORD )); then
                    command="${COMP_WORDS[index]}"
                    command_index=$index
                fi
                break
                ;;
            -*)
                (( index++ ))
                ;;
            *)
                command="$token"
                command_index=$index
                break
                ;;
        esac
    done
    if (( command_index > 0 && COMP_CWORD > command_index + 1 )); then
        verb="${COMP_WORDS[command_index+1]}"
    fi
    local top_flags="-h --help --provider --model --profile --model-class --continue -c --resume --role --new --no-session --force-provider --verbose --yolo --no-yolo --auto-memory --no-auto-memory --token-budget --tools --disallowed-tools --require-tools --allow-hooks --max-turns --print -p --format --system-prompt --append-system-prompt"
    local commands="login accounts decisions fleet web serve subscription-proxy session project inbox usage mcp otel stalls storage-format upgrade remote relay resident completion"

    if (( command_index == 0 )); then
        if [[ "$cur" == -* ]]; then
            COMPREPLY=( $(compgen -W "$top_flags" -- "$cur") )
        else
            COMPREPLY=( $(compgen -W "$commands" -- "$cur") )
        fi
        return
    fi

    case "$command" in
        login)
            COMPREPLY=( $(compgen -W "anthropic codex openai --account --replace --profile --paste" -- "$cur") )
            ;;
        accounts)
            COMPREPLY=( $(compgen -W "--json --refresh --replace --profile --paste default login logout refresh rename status anthropic codex openai" -- "$cur") )
            ;;
        decisions)
            COMPREPLY=( $(compgen -W "--account --input --questions --question" -- "$cur") )
            ;;
        fleet)
            if (( COMP_CWORD <= command_index + 1 )); then
                COMPREPLY=( $(compgen -W "watch-ci" -- "$cur") )
            elif [[ "$verb" == watch-ci && "$cur" == -* ]]; then
                COMPREPLY=( $(compgen -W "--repo --pr --root --child --head --poll-seconds --rate-limit-seconds --deadline-minutes" -- "$cur") )
            fi
            ;;
        web)
            if (( COMP_CWORD <= command_index + 1 )); then
                COMPREPLY=( $(compgen -W "install status uninstall" -- "$cur") )
            elif [[ "$verb" == uninstall && "$cur" == -* ]]; then
                COMPREPLY=( $(compgen -W "--tailscale" -- "$cur") )
            fi
            ;;
        serve)
            if [[ "$verb" == devices ]]; then
                COMPREPLY=( $(compgen -W "pair list revoke --all" -- "$cur") )
            else
                COMPREPLY=( $(compgen -W "--socket --port --ws --web --web-origin --ws-discovery --ws-origin --provider --model --cwd --read-scope --approval-reconnect-grace --tools --disallowed-tools --require-tools --allow-hooks --auto-memory --no-auto-memory devices" -- "$cur") )
            fi
            ;;
        subscription-proxy)
            COMPREPLY=( $(compgen -W "--port" -- "$cur") )
            ;;
        usage)
            COMPREPLY=( $(compgen -W "--since --by --json session model project" -- "$cur") )
            ;;
        stalls)
            COMPREPLY=( $(compgen -W "--top --json" -- "$cur") )
            ;;
        storage-format)
            COMPREPLY=( $(compgen -W "advance --expected-epoch --target-epoch" -- "$cur") )
            ;;
        upgrade)
            if (( COMP_CWORD <= command_index + 1 )); then
                COMPREPLY=( $(compgen -W "plan apply status" -- "$cur") )
            elif [[ ( "$verb" == plan || "$verb" == status ) && "$cur" == -* ]]; then
                COMPREPLY=( $(compgen -W "--json" -- "$cur") )
            elif [[ "$verb" == apply && "$cur" == -* ]]; then
                COMPREPLY=( $(compgen -W "--target" -- "$cur") )
            fi
            ;;
        remote)
            COMPREPLY=( $(compgen -W "update" -- "$cur") )
            ;;
        relay)
            if (( COMP_CWORD <= command_index + 1 )); then
                COMPREPLY=( $(compgen -W "enroll" -- "$cur") )
            elif [[ "$verb" == enroll && "$cur" == -* ]]; then
                COMPREPLY=( $(compgen -W "--server --machine --replace" -- "$cur") )
            fi
            ;;
        resident)
            if (( COMP_CWORD <= command_index + 1 )); then
                COMPREPLY=( $(compgen -W "run health" -- "$cur") )
            elif [[ "$verb" == run && "$cur" == -* ]]; then
                COMPREPLY=( $(compgen -W "--session --project" -- "$cur") )
            elif [[ "$verb" == health && "$cur" == -* ]]; then
                COMPREPLY=( $(compgen -W "--session" -- "$cur") )
            fi
            ;;
        completion)
            COMPREPLY=( $(compgen -W "zsh bash" -- "$cur") )
            ;;
        session)
            if (( COMP_CWORD <= command_index + 1 )); then
                COMPREPLY=( $(compgen -W "list rename delete export stats push pull scrub" -- "$cur") )
            else
                case "$verb" in
                    list) COMPREPLY=( $(compgen -W "--retention-dry-run --query" -- "$cur") ) ;;
                    delete) COMPREPLY=( $(compgen -W "--force" -- "$cur") ) ;;
                    export) COMPREPLY=( $(compgen -W "--out" -- "$cur") ) ;;
                    stats) COMPREPLY=( $(compgen -W "--json" -- "$cur") ) ;;
                    push) COMPREPLY=( $(compgen -W "--force --remote-home" -- "$cur") ) ;;
                    pull) COMPREPLY=( $(compgen -W "--force --remote-home --cwd" -- "$cur") ) ;;
                esac
            fi
            ;;
        project)
            if (( COMP_CWORD <= command_index + 1 )); then
                COMPREPLY=( $(compgen -W "create init discover list show memory index --canonical-integration-root --name --scope --set --from-file --project --remote-home --accept" -- "$cur") )
            else
                case "$verb" in
                    create) COMPREPLY=( $(compgen -W "--scope --canonical-integration-root --memory-profile" -- "$cur") ) ;;
                    init) COMPREPLY=( $(compgen -W "--name --scope --memory-profile" -- "$cur") ) ;;
                    memory) COMPREPLY=( $(compgen -W "push pull resolve migrate rollback finalize schema --set --from-file --project --remote-home --accept --map-kind --resolve-kind --reason" -- "$cur") ) ;;
                    index) COMPREPLY=( $(compgen -W "status rebuild search --limit" -- "$cur") ) ;;
                esac
            fi
            ;;
        inbox)
            if [[ "$verb" != maintain ]]; then
                COMPREPLY=( $(compgen -W "maintain --project" -- "$cur") )
            elif (( COMP_CWORD <= command_index + 2 )); then
                COMPREPLY=( $(compgen -W "preview apply" -- "$cur") )
            else
                COMPREPLY=( $(compgen -W "--project --offset --action --reason --retired-session retire-exact discard-info" -- "$cur") )
            fi
            ;;
        otel)
            if (( COMP_CWORD <= command_index + 1 )); then
                COMPREPLY=( $(compgen -W "receiver reclaim" -- "$cur") )
            elif [[ "$verb" == receiver ]]; then
                COMPREPLY=( $(compgen -W "--idle-exit" -- "$cur") )
            fi
            ;;
        mcp)
            if (( COMP_CWORD <= command_index + 1 )); then
                COMPREPLY=( $(compgen -W "add list show remove enable disable test login logout trust untrust" -- "$cur") )
            else
                case "$verb" in
                    add) COMPREPLY=( $(compgen -W "--scope --url --oauth --env --header" -- "$cur") ) ;;
                    list|show) COMPREPLY=( $(compgen -W "--scope --json" -- "$cur") ) ;;
                    remove|enable|disable|test|logout) COMPREPLY=( $(compgen -W "--scope" -- "$cur") ) ;;
                    login) COMPREPLY=( $(compgen -W "--scope --no-browser" -- "$cur") ) ;;
                esac
            fi
            ;;
        *)
            COMPREPLY=( $(compgen -W "$top_flags $commands" -- "$cur") )
            ;;
    esac
}

complete -F _zeta_completions zeta
"""
    )


def completion_script(shell: str) -> str:
    """Return the deterministic completion script for ``shell``."""

    if shell == "zsh":
        return zsh_script()
    if shell == "bash":
        return bash_script()
    raise ValueError(f"unsupported shell: {shell}")


__all__ = ["bash_script", "completion_script", "zsh_script"]
