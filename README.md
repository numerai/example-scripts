# Numerai Example Scripts
The official place to start playing the Numerai tournaments.

Need help? [Find us on Discord.](https://discord.gg/numerai)

## Using Agents

This branch includes skills for building, testing and uploading a first Numerai Classic model. You need a Numerai account with access to onboarding. Follow the **Agent setup** lesson for your account to clone the repository and connect your agent to Numerai MCP.

If you already have MCP access, you can clone this branch directly.

```bash
git clone --branch erik/onboarding-helpers --single-branch https://github.com/numerai/example-scripts.git
cd example-scripts
```

Start a new session in the repository root. In Codex, type `$numerai-onboarding`. In Claude Code, Cursor or Antigravity, type `/numerai-onboarding`. Claude Code needs the `.claude/skills` symlink. Keep the usual permission prompts enabled.

The [onboarding skill](.agents/skills/numerai-onboarding/SKILL.md) prepares a Python environment, [trains a model](.agents/skills/numerai-walk-forward/SKILL.md) and [tests the export](.agents/skills/numerai-model-upload/SKILL.md) before upload. It uses a Classic model slot and sets up automatic submissions. To resume, send the same prompt from the same clone. Keep `.onboarding/` private.

By default, your agent reports progress through MCP. To let the helpers report verified steps, set `NUMERAI_AUTO_MILESTONES=1` before starting your agent. The helpers use the existing `NUMERAI_MCP_AUTH` header in memory. If several environments are present, they defer to the agent. The separate `staging` mode requires the staging installer's own key and exact origin. To return to manual reporting, unset `NUMERAI_AUTO_MILESTONES` and restart your agent.

## Data building examples

- [Earnings-release features with Kev](signals/edgar_kev/): score SEC releases with a local language model and join the features by ticker and date.
- [Time-series features from Unity](numerai/time_series/): apply the sample prompt to the medium feature set, using each ticker's own history for rolling ranks, average differences, weeks since highs, and weeks since changes.

## Notebooks
We highly recommend getting started with Agents using the above section. But, if you're looking to kill some time on artisan data science, you can check out our tutorial notebooks here as well: 

- Hello Numerai: Start here if you are new! Explore the dataset and build your first model. <a target="_blank" href="https://colab.research.google.com/github/numerai/example-scripts/blob/master/numerai/hello_numerai.ipynb">
  <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/>
</a>

- Model Upload: A barebones example of how to build and upload your model to Numerai. <a target="_blank" href="https://colab.research.google.com/github/numerai/example-scripts/blob/master/numerai/example_model.ipynb">
  <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/>
</a>
