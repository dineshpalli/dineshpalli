<h1 align="center">Hello, I am Dinesh Palli. 👋</h1>
<h2 align="center">Data Engineer | Python Developer | Computational Biologist</h2>

<p align="center">
  <img width="400" height="400" src="https://user-images.githubusercontent.com/62892012/210447937-adf29dd9-60e5-40c0-8d00-57d7e39d8d68.png" alt="Dinesh Palli" />
</p>

<h3 align="center">Glad to see you here! <img alt="Profile visitors" src="https://api.visitorbadge.io/api/visitors?path=https%3A%2F%2Fgithub.com%2Fdineshpalli%2F&amp;label=Visitors&amp;labelColor=%23ff8a65&amp;countColor=%232ccce4&amp;style=plastic" /></h3>

### 📜 About

I’m a data engineer based in Hamburg, Germany. At **Neue Pressegesellschaft**, I build the pipelines and data models that six German newspaper brands use to understand how people read their articles and subscribe.

If two people share a subscription, should the dashboard count one or two? I model paid subscriptions and shared access separately so our teams can see both numbers.

I started out studying agriculture and plant sciences. During my master’s in Munich, I got hooked on writing Python for biologists. Over the past six years, I’ve worked in biomedical AI, business intelligence and data engineering.

[My website](https://www.dineshpalli.com/) · [LinkedIn](https://www.linkedin.com/in/dineshpalli/) · [Email me](mailto:himself@dineshpalli.com)

---

### 📑 Publications

**[SelfAdapt: Unsupervised Domain Adaptation of Cell Segmentation Models](https://arxiv.org/abs/2508.11411)** · IEEE, 2025

My co-authors and I developed a way to adapt cell segmentation models to unfamiliar microscope images without hand-labelling a new dataset. On LIVECell, our method improved AP₀.₅ by up to **29.6%** relative to Cellpose.

---

### 🚀 Recent Projects & Highlights

- **[E-commerce analytics pipeline](https://github.com/dineshpalli/ecommerce-analytics-pipeline)** — I generated shopping events, validated them with Pydantic and built a [conversion funnel in dbt](https://github.com/dineshpalli/ecommerce-analytics-pipeline/blob/main/dbt_project/models/marts/fct_funnel.sql). One [SQL test](https://github.com/dineshpalli/ecommerce-analytics-pipeline/blob/main/dbt_project/tests/test_funnel_integrity.sql) flags days when more people bought something than reached checkout.
- **[Cloud Resume Challenge](https://github.com/dineshpalli/cloudresumechallenge-azure)** — I originally built [my website](https://www.dineshpalli.com/) on Azure using Python Functions, Cosmos DB and Terraform. It now runs on Cloudflare Pages. I use Workers and D1 for the visitor counter and activity calendars.
- **[Squidpy](https://github.com/scverse/squidpy)** — I wrote Python readers for Visium, Vizgen and NanoString so researchers could analyse data from different imaging platforms in one notebook. Here are my [Visium contribution](https://github.com/scverse/squidpy/pull/468) and [NanoString image fix](https://github.com/scverse/squidpy/pull/546).
- **End-to-end Azure data pipeline** — I moved data from an on-premises SQL Server through Azure Data Factory and Databricks, transformed it with PySpark and used Synapse Analytics to serve the results to Power BI.
- **Advanced SQL challenges** — I completed LeetCode’s SQL 50 and StrataScratch’s Advanced SQL 25, working through joins, window functions and query optimisation.

---

### 📍 Work Experience

**Data Engineer | Neue Pressegesellschaft mbH & Co. KG (Oct 2025 — Present)**

- I moved publisher-specific rules into dbt seed files and wrote macros that read them across 49+ models. That let me onboard three more newspaper brands without copying the models for each one.
- I connected 21 sources to BigQuery with Airbyte and scheduled the loads in Airflow. I also wrote a custom connector that requests reports from Apple’s App Store Connect API and collects them when they’re ready.
- I built 17 of our 40 Snowplow event tables. I partitioned them by date and limited how much history each run reprocesses to keep BigQuery costs predictable.
- I wrote 211+ dbt tests that helped us improve article tracking coverage from roughly 1% to over 80%. I also set up 14 monitoring policies in OpenTofu, including alerts when we reach 50%, 80% and 100% of our daily scan quota.
- I work with product and marketing teams to define subscription and engagement metrics and build dashboards in Lightdash and Looker Studio.
- I also worked on our AI coding platform. I fixed bugs that marked interrupted runs as successful, tuned how many jobs could run at once and reviewed generated changes before release.

**Sales Manager | seedalive GmbH (Aug 2025 — Oct 2025)**

- I led our market entry into India, evaluated over 20 potential partners and signed our first three clients there. I also handled deployment and on-site training.

**Barista & Store Operations | Copenhagen Coffee Lab (May 2025 — Jul 2025)**

- I made coffee, served customers and helped run the shop, from opening up in the morning to coordinating supplies across branches. And yes, I can make latte art! ☕

**Business Intelligence Working Student | Olympus Europa EMEA (Feb 2024 — Feb 2025)**

- I built a Python pipeline that brought together database and ERP records for regulatory reporting, and automated KPI dashboards in Power BI.
- I digitised operational workflows with Microsoft Power Apps, reducing processing time by 37.48%.

**Machine Learning Working Student | Charité – Universitätsmedizin Berlin (Dec 2022 — Feb 2024)**

- I trained deep learning models for cell segmentation, tracked experiments with Weights & Biases and built a visualisation tool for single-cell data.

**Biomedical AI · [Master’s thesis](https://github.com/dineshpalli/masterthesis) | Helmholtz AI (Feb 2023 — Aug 2023)**

- I combined scDINO image embeddings with Neighbourhood Components Analysis to group similar cells. Across three datasets with 22,000+ labelled images, I improved cluster purity by 26.31%.

**Open-Source Developer | Helmholtz AI (Nov 2021 — Jul 2022)**

- I contributed data readers and tutorials to Squidpy, working with datasets of more than 250,000 rows. I also contributed to [PolarityJam](https://polarityjam.readthedocs.io/en/latest/), a Python tool for analysing cells in microscopy images.

**Teaching**

I tutored 72 students in machine learning for image analysis at Hasso Plattner Institute and 28 students in single-cell RNA sequencing analysis with Scanpy at Helmholtz AI.

---

### ⚽ Hobbies & Interests

When I’m not busy being a full-time nerd, I’m probably [working out](https://www.strava.com/athletes/101566949), playing badminton, trying a new recipe or halfway through a [book](https://www.goodreads.com/dineshpalli). I also enjoy backpacking, skating, swimming and [writing on Quora](https://www.quora.com/profile/Dinesh-Palli).

I believe nothing is as good if you don’t share it. Keep smiling! 😄

---

### 💼 Technical Skills

**Data engineering**

![Airbyte](https://img.shields.io/badge/Airbyte-5145CD?style=flat&logo=airbyte&logoColor=white)
![Airflow](https://img.shields.io/badge/Airflow-016D77?style=flat&logo=apacheairflow&logoColor=white)
![BigQuery](https://img.shields.io/badge/BigQuery-275DB3?style=flat&logo=googlebigquery&logoColor=white)
![dbt](https://img.shields.io/badge/dbt-BF4228?style=flat)
![Snowplow](https://img.shields.io/badge/Snowplow-6235A5?style=flat)
![Databricks](https://img.shields.io/badge/Databricks-B92E20?style=flat&logo=databricks&logoColor=white)
![PySpark](https://img.shields.io/badge/PySpark-9C370F?style=flat&logo=apachespark&logoColor=white)

**Languages & databases**

![Python](https://img.shields.io/badge/Python-306998?style=flat&logo=python&logoColor=white)
![SQL](https://img.shields.io/badge/SQL-385B75?style=flat)
![Bash](https://img.shields.io/badge/Bash-38444C?style=flat&logo=gnubash&logoColor=white)
![R](https://img.shields.io/badge/R-276DC3?style=flat&logo=r&logoColor=white)
![JavaScript](https://img.shields.io/badge/JavaScript-F7DF1E?style=flat&logo=javascript&logoColor=111827)
![MySQL](https://img.shields.io/badge/MySQL-246387?style=flat&logo=mysql&logoColor=white)
![SQL Server](https://custom-icon-badges.demolab.com/badge/SQL%20Server-A82626?style=flat&logo=mssqlserver-white&logoColor=white)

**Analytics & reporting**

![Lightdash](https://img.shields.io/badge/Lightdash-5937AC?style=flat)
![Looker Studio](https://img.shields.io/badge/Looker%20Studio-235CB9?style=flat&logo=looker&logoColor=white)
![Power BI](https://custom-icon-badges.demolab.com/badge/Power%20BI-F2C811?style=flat&logo=power-bi&logoColor=111827)
![Tableau](https://custom-icon-badges.demolab.com/badge/Tableau-155681?style=flat&logo=tableau&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-B12B37?style=flat&logo=streamlit&logoColor=white)
![Matplotlib](https://custom-icon-badges.demolab.com/badge/Matplotlib-2D6677?style=flat&logo=matplotlib&logoColor=white)

**Cloud & infrastructure**

![Google Cloud](https://img.shields.io/badge/Google%20Cloud-285FB9?style=flat&logo=googlecloud&logoColor=white)
![Azure](https://custom-icon-badges.demolab.com/badge/Azure-006DC2?style=flat&logo=msazure&logoColor=white)
![AWS](https://custom-icon-badges.demolab.com/badge/AWS-232F3E?style=flat&logo=aws&logoColor=white)
![Cloudflare](https://img.shields.io/badge/Cloudflare-E57818?style=flat&logo=cloudflare&logoColor=111827)
![Docker](https://img.shields.io/badge/Docker-1766B4?style=flat&logo=docker&logoColor=white)
![OpenTofu](https://img.shields.io/badge/OpenTofu-FFDA18?style=flat&logo=opentofu&logoColor=111827)
![Terraform](https://img.shields.io/badge/Terraform-6543BA?style=flat&logo=terraform&logoColor=white)

**Machine learning & scientific computing**

![PyTorch](https://img.shields.io/badge/PyTorch-BD3422?style=flat&logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-156F86?style=flat&logo=scikitlearn&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-BA4704?style=flat&logo=tensorflow&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=flat&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-285576?style=flat&logo=numpy&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-A94406?style=flat&logo=jupyter&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-FFD21E?style=flat&logo=huggingface&logoColor=111827)

**Version control & delivery**

![Git](https://img.shields.io/badge/Git-AE3927?style=flat&logo=git&logoColor=white)
![GitHub Actions](https://img.shields.io/badge/GitHub%20Actions-1765AB?style=flat&logo=githubactions&logoColor=white)
![Bitbucket Pipelines](https://img.shields.io/badge/Bitbucket%20Pipelines-0052CC?style=flat&logo=bitbucket&logoColor=white)
![Azure DevOps](https://custom-icon-badges.demolab.com/badge/Azure%20DevOps-006DBB?style=flat&logo=azure-devops-white&logoColor=white)
![Codecov](https://img.shields.io/badge/Codecov-B41255?style=flat&logo=codecov&logoColor=white)

---

### 📈 My GitHub Stats

[![GitHub followers](https://img.shields.io/github/followers/dineshpalli?label=Followers&logo=github&style=flat&color=286A49)](https://github.com/dineshpalli?tab=followers)
[![GitHub stars](https://img.shields.io/github/stars/dineshpalli?label=Stars&logo=github&style=flat&color=285AA0)](https://github.com/dineshpalli?tab=repositories)
[My merged pull requests](https://github.com/search?q=is%3Apr+author%3Adineshpalli+is%3Amerged&type=pullrequests)

[![Lines changed across GitHub and Bitbucket over the last 366 days](https://www.dineshpalli.com/api/heatmap/lines.svg)](https://www.dineshpalli.com/#activity)

[![Contributions across GitHub and Bitbucket over the last 366 days](https://www.dineshpalli.com/api/heatmap/contributions.svg)](https://www.dineshpalli.com/?metric=contributions#activity)

[![Push and Pull · My workouts by activity type over the last 366 days](https://www.dineshpalli.com/api/heatmap/push-and-pull.svg)](https://www.dineshpalli.com/?metric=fitness#activity)

<sub>Click a calendar to explore individual days on my website.</sub>

---

### 🤝 Connect With Me

[![Website](https://img.shields.io/badge/Website-2A526A?style=flat)](https://www.dineshpalli.com/)
[![Email](https://img.shields.io/badge/Email-404B59?style=flat&logo=maildotru&logoColor=white)](mailto:himself@dineshpalli.com)
[![LinkedIn](https://custom-icon-badges.demolab.com/badge/LinkedIn-0A66C2?style=flat&logo=linkedin-white&logoColor=white)](https://www.linkedin.com/in/dineshpalli/)
[![XING](https://img.shields.io/badge/XING-006567?style=flat&logo=xing&logoColor=white)](https://www.xing.com/profile/Dinesh_Palli/)
[![LeetCode](https://img.shields.io/badge/LeetCode-262626?style=flat&logo=leetcode&logoColor=white)](https://leetcode.com/DineshPalli/)
[![Quora](https://img.shields.io/badge/Quora-A72723?style=flat&logo=quora&logoColor=white)](https://www.quora.com/profile/Dinesh-Palli)
[![Strava](https://img.shields.io/badge/Strava-CB4000?style=flat&logo=strava&logoColor=white)](https://www.strava.com/athletes/101566949)
[![Goodreads](https://img.shields.io/badge/Goodreads-664B34?style=flat&logo=goodreads&logoColor=white)](https://www.goodreads.com/dineshpalli)
[![X](https://img.shields.io/badge/X-14171A?style=flat&logo=x&logoColor=white)](https://x.com/Dinesh_Palli)
[![Instagram](https://img.shields.io/badge/Instagram-B62C67?style=flat&logo=instagram&logoColor=white)](https://www.instagram.com/dinesh_palli/)
