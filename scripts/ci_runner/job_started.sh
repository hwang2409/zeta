#!/bin/sh
# Job-started hook of the self-hosted macOS runner (ZETA-583). The runner runs it before the
# first step of every job (ACTIONS_RUNNER_HOOK_JOB_STARTED); a non-zero exit fails the job
# before any job code runs. The workflow file of a pull request comes from the PR itself, so a
# fork can change its runs-on; this hook is the check a fork cannot edit. It reads only the event
# payload GitHub wrote. Allowed: a push to main, and a pull_request whose head is a branch of this
# repository, in the two macOS workflows, and a workflow_dispatch of ci-macos-main.yml on main
# (the proof run; dispatch needs write access). Everything else fails here. install.sh copies it to a
# root-owned folder, so a job (which runs as ghrunner) cannot change it.
set -u
repo=hwang2409/zeta

refuse() {
  echo "::error title=self-hosted runner refused this job::$1"
  exit 1
}

field() {
  /usr/bin/plutil -extract "$1" raw -o - "$GITHUB_EVENT_PATH" 2>/dev/null
}

[ "${GITHUB_REPOSITORY:-}" = "$repo" ] || refuse "repository ${GITHUB_REPOSITORY:-unset} is not $repo"
[ -r "${GITHUB_EVENT_PATH:-}" ] || refuse "no event payload"
case "${GITHUB_WORKFLOW_REF:-}" in
  "$repo/.github/workflows/ci-macos-label.yml@"* | "$repo/.github/workflows/ci-macos-main.yml@"*) ;;
  *) refuse "workflow ${GITHUB_WORKFLOW_REF:-unset} may not use this runner" ;;
esac

case "${GITHUB_EVENT_NAME:-}" in
  push)
    [ "${GITHUB_REF:-}" = refs/heads/main ] || refuse "push to ${GITHUB_REF:-unset}, not main"
    ;;
  workflow_dispatch)
    case "${GITHUB_WORKFLOW_REF:-}" in
      "$repo/.github/workflows/ci-macos-main.yml@refs/heads/main") ;;
      *) refuse "dispatch of ${GITHUB_WORKFLOW_REF:-unset}; only ci-macos-main.yml on main runs here" ;;
    esac
    [ "${GITHUB_REF:-}" = refs/heads/main ] || refuse "dispatch on ${GITHUB_REF:-unset}, not main"
    ;;
  pull_request)
    head=$(field pull_request.head.repo.full_name) || refuse "pull request without a head repository (deleted fork)"
    base=$(field pull_request.base.repo.full_name) || refuse "pull request without a base repository"
    [ "$head" = "$repo" ] && [ "$base" = "$repo" ] || refuse "pull request from $head; only branches of $repo run here"
    ;;
  *)
    refuse "event ${GITHUB_EVENT_NAME:-unset} may not use this runner"
    ;;
esac
echo "self-hosted runner accepted: $GITHUB_EVENT_NAME of $GITHUB_REPOSITORY"
