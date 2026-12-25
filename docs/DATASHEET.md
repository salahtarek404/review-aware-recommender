# Datasheet: data used in this project

Format inspired by Gebru et al., "Datasheets for Datasets" (CACM, 2021).

**Source.** Amazon Reviews 2023, collected by the McAuley Lab (UC San Diego), https://amazon-reviews-2023.github.io. Hou et al., "Bridging Language and Items for Retrieval and Recommendation", arXiv:2403.03952, 2024.

**What we use.** One product category (default `Video_Games`), with two files:

- **Reviews:** rating, title, text, product ID, anonymised user ID, timestamp, helpful votes, verified-purchase flag.
- **Product metadata:** title, category, store, price, description, average rating.

**Collection.** The data was collected by the dataset authors from public Amazon product pages. We do not scrape anything ourselves.

**Personal information.** Reviewers appear only as opaque user ID strings. Review text can still contain names or other personal details written by reviewers. Because of that:

- We do not try to link or re-identify users.
- The demo shows only truncated IDs.
- Review text is never published outside the model outputs.

**Known biases.**

- Ratings are J-shaped: most are 5 stars, with a second peak at 1 star.
- Active users and popular products dominate the data.
- Star labels are only weak supervision for sentiment: a 4-star review can still complain.
- Some reviews may be incentivised or fake. We remove obvious spam bursts and copy-pasted texts, but cannot catch everything.

**Processing.** See `src/p02_preprocess.py`. Every filtering step is counted in `output/metrics/<category>/preprocess.json`.

**License and terms.** Research use, under the dataset's terms. This repository does not redistribute the data. Users download it from the source.

**Retention.** The raw and processed data stay on the team's machines or cloud workspace and are deleted after the course.
