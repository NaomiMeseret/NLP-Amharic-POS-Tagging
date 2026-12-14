@'

\# Live demo script (Feven presents, about 2 minutes)



\## Before the presentation

\- Laptop has the repo, with `pip install -r requirements.txt` done

\- Test-run the app once

\- Keep a screenshot of the app output in the slides as a backup



\## Start the app (repo root)

python -m streamlit run src/integration/streamlit\_app.py



\## Steps

1\. Show the app is loading the saved model (no retraining).

2\. Type: ነገ ወደ ገበያ እንሄዳለን።

&#x20;  Say: "ወደ is a known preposition (PREP). እንሄዳለን። is unknown,

&#x20;  flagged <UNK>, but still tagged VP from context."

3\. Type: የኢትዮጵያ አቪዬሽን ዩኒቨርሲቲ በተለያዩ ሙያዎች ያሰለጠናቸውን 1,718 ተማሪዎች አስመርቋል።

&#x20;  Say: "አቪዬሽን (aviation) was never seen in training, but the model

&#x20;  still tags it N from the surrounding words."

4\. Use the unknown-word filter to show only <UNK> tokens.

5\. Point out the limitation: punctuation attached to the last word

&#x20;  (እንሄዳለን።) makes it unknown, because WIC splits punctuation off.



\## If the live demo fails

python -m scripts.run\_demo

Then open outputs/demonstrations/tagger\_demo.tsv, or show the backup screenshot.

'@ | Set-Content -Encoding UTF8 presentation\\demo\_script.md

