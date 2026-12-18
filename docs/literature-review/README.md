# Literature review of video characteristics

The review behind the candidate feature set of MAVIC (article: section "A
Literature-Grounded Vocabulary for Representation Analysis", Table 1,
Appendix A and Appendix I).

**Search.** ACM Digital Library and Scopus, for publications combining "online
video*" with "video feature*" or its synonyms. Of 296 publications screened
manually, 30 were kept as potentially relevant for computational processing
in the humanities and social sciences.

**Coding.** Every video characteristic a publication mentions is one row:
434 mentions, 341 unique characteristics. Each is assigned to one of nine
categories and coded for whether it was recorded systematically and whether
it was obtained through a described algorithmic pathway (measured
computationally: 83 mentions).

## Files

| File | Content |
| --- | --- |
| `characteristics.csv` | One row per mention: `publication`, `year`, `characteristic`, `systematically_recorded`, `measured_computationally`, `category` |
| `publications.csv` | One row per publication: venue, field, research goal and methodology, number of characteristics, methods used, DOI |
| `literature_review.xlsx` | The same in the spreadsheet used for coding (sheets "Feature Literature Overview" and "Paper Types") |

Characteristics are paraphrased from the publications, not quoted.

| Category | Mentions | Measured computationally |
| --- | ---: | ---: |
| Genre | 113 | 1 |
| Engagement | 90 | 20 |
| Linguistics | 67 | 9 |
| Visual | 42 | 20 |
| Presenter | 37 | 16 |
| Metadata | 35 | 11 |
| Other | 30 | 1 |
| Channel | 12 | 1 |
| Audio | 8 | 4 |
| **Total** | **434** | **83** |

## Licence

CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Please cite the
article.
