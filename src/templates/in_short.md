## In short

An AI agent keeps a written notebook of lessons and rewrites it after every new puzzle. The paper says that after many rewrites, the notebook makes GPT-5.4 worse than having no notebook at all.

- **The main claim holds.** In the authors' own data, accuracy falls from 58.5% to 38.5%; in my two re-runs, from 63.6% to 30–33%.
- **Measured the way the paper describes, the drop is smaller:** about 11 points instead of 20. A few other details (how the puzzles were picked, what "ten runs" means, one table value) don't match the authors' data either.
- **A likely reason:** after each rewrite, the notebook mostly describes the last type of puzzle it saw (about 9 times out of 10), so it stops helping on the other types. That's where most of the drop comes from.
- **Check it yourself:** everything reruns in about a minute, for free, with no API key.
