# Codex capability notes

Prepared against current official documentation on **2026-11-21**. These notes
support the starter design; they do not establish availability in the user's
account or verify that a billion-token campaign will run uninterrupted.

| Capability | Documented behavior | What launch must verify |
|---|---|---|
| Native subagents | Parent delegates to role-configured child threads | Tools actually exposed, working dispatch, observed concurrency |
| Custom roles | `.codex/agents/*.toml` files with `name`, `description`, `developer_instructions`; optional model/effort | Project trusted, role files discovered, actual selected models |
| Child limit | `agents.max_concurrent_threads_per_session`; excludes primary | Runtime may impose a lower cap |
| Native Goal | `/goal <objective>`; objective at most 4,000 characters; automatic continuation | Goal active in installed client and normal permission envelope |
| Goal allowance | `goals.max_goal_token_budget` sets the new-goal default and maximum | Effective allowance and whether descendant tokens are included |
| Goal controls | Pause/resume/edit; replacing objective can reset usage accounting | Keep the objective stable and save evolving plans in repo files |
| Reporting thread | Native child activity can be inspected in supported UI or CLI `/subagents` | Actual navigation path; no claim of independent push notifications |
| Worktrees | Separate Git checkouts isolate file edits | Every worker receives its exact path; threads alone do not isolate files |

## Official sources

1. [Subagents and custom role configuration](https://learn.chatgpt.com/docs/agent-configuration/subagents)
2. [Configuration reference](https://learn.chatgpt.com/docs/config-file/config-reference)
3. [Long-running work and Goals](https://learn.chatgpt.com/docs/long-running-work)
4. [Models](https://learn.chatgpt.com/docs/models)
5. [Git worktrees](https://learn.chatgpt.com/docs/environments/git-worktrees)
6. [App server](https://learn.chatgpt.com/docs/app-server)
7. [CLI commands and Goal objective limits](https://learn.chatgpt.com/docs/developer-commands?surface=cli#set-or-view-a-task-goal-with-goal)
8. [Project trust and configuration precedence](https://learn.chatgpt.com/docs/config-file/config-basic#configuration-precedence)

The local CLI present during preparation reported `codex-cli 0.172.0-alpha.2`.
Only read-only capability inspection was performed. Starter unit tests do not
exercise actual native model dispatch, account quotas, UI notifications or Goal
continuation. The launch coordinator must validate those in its real environment.

## Configuration choices

The starter uses `features.goals = true`, `agents.enabled = true`, seven requested
child slots, explicit child role model/effort settings, and the native Goal
allowance. It does not change sandbox permissions or the approval policy. It
does not use the deprecated `features.multi_agent` flag or duplicate legacy role
registration. Project `.codex` configuration loads only for trusted projects;
ensure it loads before creating a new Goal.

There is no verified documentation claim here that a primary Goal's usage counter
includes every child. Native allowance, aggregate campaign usage and account
quota are separate in the reporting schema. Similarly, a continuously updated
report file and a child thread do not guarantee OS/mobile push delivery. The
local viewer is a read-only file reader with no LLM calls or scheduling logic.
