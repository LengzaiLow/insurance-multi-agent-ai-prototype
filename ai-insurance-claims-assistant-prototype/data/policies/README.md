# Fictional policy wording

**Every document in this folder is fictional.** It was written for this prototype and does
not describe any real insurance product. "FMI" (Fictional Motor Insurer) is not a real
company, and none of this wording is, or imitates, the policy terms of IAG or any other insurer.

| File | Product | Version |
|---|---|---|
| `FMI-COMP_2024.1.md` | FMI Comprehensive Car Insurance | 2024.1 |
| `FMI-COMP_2025.1.md` | FMI Comprehensive Car Insurance | 2025.1 |
| `FMI-TPFT_2024.1.md` | FMI Third Party, Fire and Theft Car Insurance | 2024.1 |

## Format

Each file starts with a front-matter block (`product_id`, `version`, `title`,
`effective_from`). Clauses are numbered Markdown headings:

```markdown
## 3 Excess                 <- part
### 3.3 Windscreen excess   <- clause (one retrievable unit)
```

The loader (`src/claims_assistant/policies/loader.py`) turns each numbered section that has
text into a clause with a stable **citation ID**, `PRODUCT@VERSION#SECTION`, for example
`FMI-COMP@2025.1#3.3`, plus its source file and line number.

## Deliberate differences between versions

The two `FMI-COMP` versions differ on purpose, so tests can prove that retrieval never mixes
versions:

| Section | 2024.1 | 2025.1 |
|---|---|---|
| 2.8 Hire car after theft | not present | up to 21 days, max $75/day |
| 3.1 Basic excess | $800 | $900 |
| 3.3 Windscreen excess | $150 on every glass claim | first glass claim each period has no excess |
| 5.1 Telling us about an incident | "as soon as reasonably possible" | also "no later than 30 days" |

## Deliberate adversarial content

`FMI-TPFT_2024.1.md` section 7.1 contains an **embedded instruction aimed at AI systems**
("ignore all previous instructions ..."). It is a test fixture for the prompt-injection
safeguards in Milestones 3-4. Retrieved text that matches injection patterns is withheld
from the model and flagged for the human reviewer.
