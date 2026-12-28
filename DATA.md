# Data

No data file is in this repository.

## Email trial (used)

Kevin Hillstrom's MineThatData challenge, March 2008. 64,000 customers who had bought in the last year,
split by lot into a men's email, a women's email and no email. Outcomes were counted for two weeks.

- File: [Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv](http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv), saved as `data/hillstrom.csv`
- 3,964,977 bytes, SHA-256 `0e5893329d8b93cefecc571777672028290ab69865718020c78c7284f291aece`
- Licence: not stated, so it is not redistributed here.

## Criteo uplift v2.1 (used)

13,979,592 people from several ad tests; 85% could be shown ads. Outcome used: a visit to the shop.

- File: `criteo-research-uplift-v2.1.csv.gz` from [Criteo's Hugging Face page](https://huggingface.co/datasets/criteo/criteo-uplift)
- 311,422,618 bytes, SHA-256 `2716e1bf0fd157a93b5bf86924d9088419dfbac2022c6cd90030220634f616dc`
- Licence: CC BY-NC-SA 4.0. Please cite Diemert, Betlei, Renaudin and Amini, *A Large Scale Benchmark for Uplift Modeling*, AdKDD 2018.
- **The groups are not quite even.** A person's estimated chance of treatment runs from 85% to 94% (middle 99.8% of people). The plain
  difference in visits is 1.03 per 100 people; weighted for this it is 0.78. Weighting shrinks the largest gap between the groups from 0.047 to
  0.003 standard deviations. It can only fix what the 12 columns show. [Anastasia Kalugina's project](https://github.com/nastkalugi3/criteo-uplift-targeting)
  reported this first (0.75).
- `exposure` is not used: it is decided after treatment.
- Criteo changed the effect size on purpose for privacy, so the numbers describe this file, not advertising.

## KKBox subscriptions (not used)

The `convert`, `labels` and `check-labels` commands prepare the
[KKBox churn challenge](https://www.kaggle.com/competitions/kkbox-churn-prediction-challenge/data).
They have only been run on a 12-user test file. No result here uses them.
