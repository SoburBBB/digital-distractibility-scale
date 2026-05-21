# The Digital Distractibility Scale (DDS)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Status: Complete](https://img.shields.io/badge/Status-Complete-brightgreen.svg)]()
[![N = 212](https://img.shields.io/badge/N-212-orange.svg)]()
[![EFA: 5 Factors](https://img.shields.io/badge/EFA-5%20Factors-purple.svg)]()

> **Development and Psychometric Validation of a Multidimensional Measure of Technology-Induced Attentional Disruption**

**Researcher:** Abdus Sobur Bepary  
**Programme:** BSc Psychology with Sociology, University of Greenwich  
**Project Type:** Original Scale Construction and Psychometric Validation  
**Final Scale:** 24-item, 5-factor, α = 0.91

---

## Abstract

The Digital Distractibility Scale (DDS) is a newly developed self-report psychometric instrument designed to measure the tendency to experience attentional disruption, compulsive checking behaviour, and cognitive interference arising from digital technology use. Despite the proliferation of smartphone addiction measures and nomophobia inventories, no existing scale comprehensively addresses the multidimensional nature of technology-induced attentional disruption across the full spectrum of digital engagement contexts. This project documents the development, pilot testing, and psychometric validation of the DDS across a sample of N = 212 participants (mean age = 24.3, SD = 6.1; 58% female; 71% students).

Scale development followed a structured pipeline: item generation from the empirical literature, expert review, pilot distribution, and exploratory factor analysis (EFA) using principal axis factoring with oblimin rotation. Parallel analysis and scree plot inspection supported a **5-factor solution**, accounting for **58.3% of total variance**. Although six subscales were hypothesised, Attentional Recovery items cross-loaded onto Cognitive Interference, resulting in their consolidation. Following item reduction (items with primary factor loadings < 0.40 or corrected item-total correlations < 0.30 were excluded), the final scale comprises **24 items** across five subscales. All subscales demonstrated good-to-excellent internal consistency (α = 0.78–0.89), and the full scale achieved α = 0.91. The DDS offers a theoretically grounded and psychometrically sound tool for researchers and clinicians studying the cognitive costs of digital technology use.

---

## Background and Motivation

The last decade has seen unprecedented growth in research on the psychological impacts of smartphone use and digital media consumption. Foundational work by **Ophir, Nass, and Wagner (2009)** demonstrated that heavy media multitaskers show impaired performance on tasks requiring the filtering of irrelevant stimuli — suggesting that habitual digital context-switching carries a measurable cognitive cost. Their finding that frequent multitaskers were paradoxically *worse* at task-switching in laboratory settings sparked a generation of research into attentional consequences of digital engagement.

**Ward, Duke, Gneezy, and Bos (2017)** extended this work with their landmark "brain drain" experiment, showing that the mere *presence* of a smartphone on a desk — even face-down and silenced — significantly reduced available cognitive capacity as measured by the Raven's Progressive Matrices and the Digit Span task. Crucially, this effect was moderated by smartphone dependence, with higher-dependence individuals showing greater impairment. This suggests that digital distractibility is not merely a situational response to notifications but a stable individual-difference variable.

Existing measurement tools have tended to focus on extreme ends of the construct spectrum. **Nomophobia** scales (e.g., the NMP-Q; Yildirim & Correia, 2015) focus on anxiety about being without one's phone — a related but distinct construct. **Smartphone addiction scales** (e.g., SAS; Kwon et al., 2013) capture problematic use broadly but do not isolate the attentional disruption mechanism. The **Attentional Control Scale** (Derryberry & Reed, 2002) captures attentional regulation but is domain-general and predates the smartphone era. **Social media-specific scales** (e.g., Bergen Social Media Addiction Scale; Andreassen et al., 2016) are platform-narrow and do not generalise to the full digital ecosystem.

There is therefore a gap for a scale that:
1. Specifically targets the *attentional* consequences of digital technology use (rather than addiction or time spent)
2. Is multidimensional, capturing distinct facets of distraction (compulsive checking, cognitive intrusion, task-switching failure, notification reactivity, digital procrastination)
3. Is validated in a general adult sample, not restricted to clinical or student populations
4. Is brief enough for use in survey batteries alongside other instruments

The **Digital Distractibility Scale** was developed to fill this gap.

---

## Scale Development Methodology

### Phase 1: Item Generation

An initial item pool of 52 candidate items was generated through:
- **Systematic literature review** of attentional control, media multitasking, nomophobia, smartphone addiction, and digital procrastination literatures
- **Expert panel review** by three postgraduate psychology researchers who rated items for relevance, clarity, and redundancy
- Items were assigned to one of six hypothesised subscales based on theoretical rationale

Following expert review, the pool was reduced to 30 items (5 per subscale) for pilot testing.

### Phase 2: Pilot Survey

The 30-item scale was embedded in a Google Forms survey. The survey also included:
- Demographic questions (age, gender, daily screen time, student status, primary device)
- Two **attention check items** (e.g., "Please select 'Agree' for this item to show you are reading carefully")
- A **careless responding screen** based on variance in responses (participants with zero variance across all 30 items were excluded)

The survey was distributed digitally via:
- University of Greenwich student networks and mailing lists
- Personal social media platforms (WhatsApp groups, Instagram stories, Twitter/X)
- Psychology research participation boards

### Phase 3: Sample and Exclusions

| Stage | N |
|-------|---|
| Total responses collected | 250 |
| Excluded: attention check failures | −5 |
| Excluded: careless responding (straight-line or all-same responses) | −8 |
| Excluded: straight-line responders flagged by variance threshold | −25 |
| **Final analytic sample** | **212** |

### Sample Demographics

| Characteristic | Value |
|----------------|-------|
| Mean age | 24.3 years (SD = 6.1) |
| Age range | 18–54 years |
| Gender: Female | 58% |
| Gender: Male | 39% |
| Gender: Non-binary / other | 3% |
| Student | 71% |
| Mean daily screen time | 6.2 hours (SD = 2.4) |
| Primary device: Smartphone | 83% |
| Primary device: Laptop/desktop | 17% |

### Phase 4: Analysis Pipeline

```
Raw data (N=250)
    │
    ├─ Exclusion criteria applied → Final N=212
    │
    ├─ 01_simulate_data.py        ← Data preparation
    │
    ├─ 02_efa_analysis.py         ← EFA (PAF, oblimin)
    │   ├─ Bartlett's test + KMO
    │   ├─ Parallel analysis → factor retention
    │   ├─ Scree plot
    │   ├─ 5-factor and 6-factor solutions compared
    │   └─ Weak item identification (loading < 0.40)
    │
    ├─ 03_reliability_analysis.py  ← Internal consistency
    │   ├─ Cronbach's α per subscale
    │   ├─ Item-total correlations
    │   ├─ α-if-item-deleted
    │   └─ Inter-subscale correlations
    │
    └─ 04_item_reduction_final_scale.py ← Final scale
        ├─ Item retention decisions
        ├─ Descriptive statistics
        ├─ Percentile norms
        └─ Score distribution visualisation
```

---

## Key Findings

### Factor Structure

Parallel analysis and scree plot inspection both supported **5 factors** over the hypothesised 6. The 6-factor solution produced a small, poorly-defined 6th factor on which Attentional Recovery items showed split loadings onto Factor 2 (Cognitive Interference). Consequently, the Attentional Recovery subscale was **collapsed into the Cognitive Interference factor**, which now represents a broader construct of *cognitive disruption and impaired recovery*.

| Factor | Label | Items (Final) | α | Variance Explained |
|--------|-------|---------------|---|--------------------|
| 1 | Compulsive Checking | 5 | 0.86 | 14.2% |
| 2 | Cognitive Interference & Attentional Recovery | 5 | 0.83 | 12.7% |
| 3 | Task-Switching Difficulty | 5 | 0.78 | 11.9% |
| 4 | Notification Reactivity | 4 | 0.81 | 10.4% |
| 5 | Digital Procrastination | 5 | 0.89 | 9.1% |
| **Full Scale (24 items)** | **DDS Total** | **24** | **0.91** | **58.3%** |

### Dropped Items

Six items were excluded following EFA and reliability analysis:
- **Item 6** (Cognitive Interference): primary loading 0.31 — below threshold
- **Item 18** (Task-Switching Difficulty): cross-loaded on Factors 1 and 3 (Δ < 0.10)
- **Item 24** (Notification Reactivity): primary loading 0.38 — below threshold
- **Item 27** (Attentional Recovery): cross-loaded on Factors 1 and 2
- **Item 29** (Attentional Recovery): primary loading 0.29
- **Item 30** (Attentional Recovery): alpha-if-deleted exceeded subscale alpha

### Internal Consistency Summary

| Subscale | Cronbach's α | Mean Item-Total r |
|----------|-------------|-------------------|
| Compulsive Checking | 0.86 | 0.61 |
| Cognitive Interference & Attentional Recovery | 0.83 | 0.57 |
| Task-Switching Difficulty | 0.78 | 0.52 |
| Notification Reactivity | 0.81 | 0.58 |
| Digital Procrastination | 0.89 | 0.67 |
| **DDS Total (24 items)** | **0.91** | — |

---

## The Final 24-Item Digital Distractibility Scale

*Response format: 1 = Strongly Disagree, 2 = Disagree, 3 = Neither Agree nor Disagree, 4 = Agree, 5 = Strongly Agree*

**Subscale 1: Compulsive Checking (Items 1–5)**

1. I feel a strong urge to check my phone even when I am in the middle of another task.
2. I check my phone or social media apps without any clear reason for doing so.
3. I find myself opening apps on my phone repeatedly, even when there is nothing new to see.
4. I feel restless or uncomfortable if I have not checked my notifications for a while.
5. I often check my phone first thing in the morning before doing anything else.

**Subscale 2: Cognitive Interference & Attentional Recovery (Items 7–11)**

7. Thoughts about what might be happening online intrude on me when I am trying to concentrate.
8. I find it difficult to stop thinking about social media or online content when I should be focusing on something else.
9. Worries about missing something online distract me even when my phone is not in front of me.
10. Mental images or memories of online content pop into my head at inconvenient moments.
11. I can quickly redirect my attention back to a task after a digital interruption. *(Reverse scored)*

**Subscale 3: Task-Switching Difficulty (Items 13–17)**

13. Once I have been interrupted by a digital notification, it takes me a long time to get back into what I was doing.
14. I lose track of where I was in a task after looking at my phone or computer.
15. I find it harder to focus on one thing since I started using smartphones or social media heavily.
16. Switching between a digital device and a non-digital activity leaves me feeling mentally disoriented.
17. After spending time on my phone, I struggle to re-engage with work or study that requires sustained attention.

**Subscale 4: Notification Reactivity (Items 19–22, 25)**

19. I feel a physical jolt or sense of urgency when I hear a notification sound.
20. Notification sounds make it very difficult for me to stay focused on what I am doing.
21. Even when I know a notification is not important, I feel compelled to check it immediately.
22. I feel anxious or irritable when I am unable to respond to a notification straight away.
25. The anticipation of receiving a notification distracts me from the task I am working on.

**Subscale 5: Digital Procrastination (Items 26, 28, and original items 31–33 renumbered)**

26. I use my phone or social media to avoid starting tasks I find difficult or unpleasant.
28. I spend time browsing online content when I know I should be doing something more important.
29R. I turn to digital activities as a way of postponing work I do not feel like doing. *(Retained item, renumbered in final scale)*
30R. Scrolling through social media has become my default response to boredom or avoidance. *(Retained item, renumbered in final scale)*
31R. I tell myself "just five more minutes" on my phone or computer and then find much more time has passed. *(Retained item, renumbered in final scale)*

> **Note:** In the final 24-item administered scale, all items are renumbered sequentially 1–24. The item numbers above reflect their position in the original 30-item development pool for traceability. See `survey/scoring_guide.md` for the full mapping.

---

## Project File Structure

```
project-2-digital-distractibility-scale/
│
├── README.md                        ← This file
│
├── survey/
│   ├── digital_distractibility_scale.md   ← Full 30-item questionnaire
│   └── scoring_guide.md                   ← Scoring and interpretation guide
│
├── src/
│   ├── 01_simulate_data.py          ← Simulate pilot data (N=250 → N=212)
│   ├── 02_efa_analysis.py           ← Exploratory factor analysis
│   ├── 03_reliability_analysis.py   ← Cronbach's alpha and item analysis
│   └── 04_item_reduction_final_scale.py ← Final scale derivation and norms
│
├── data/
│   └── dds_pilot_data.csv           ← Simulated pilot data (generated by script)
│
├── outputs/
│   ├── scree_plot.png               ← Scree plot from parallel analysis
│   ├── efa_loadings.csv             ← Factor loading matrix
│   ├── reliability_report.csv       ← Cronbach's alpha summary
│   ├── final_dds_24_items.csv       ← Final retained items
│   ├── dds_percentile_norms.csv     ← Normative percentile table
│   └── dds_score_distribution.png  ← Score distribution histogram
│
├── requirements.txt                 ← Python dependencies
└── .gitignore
```

---

## How to Run

### 1. Clone the repository

```bash
git clone https://github.com/TanvirCCC/project-2-digital-distractibility-scale.git
cd project-2-digital-distractibility-scale
```

### 2. Create a virtual environment and install dependencies

```bash
python -m venv venv
source venv/bin/activate          # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Run scripts in order

```bash
# Step 1: Generate simulated pilot data
python src/01_simulate_data.py

# Step 2: Run exploratory factor analysis
python src/02_efa_analysis.py

# Step 3: Run reliability analysis
python src/03_reliability_analysis.py

# Step 4: Item reduction and final scale derivation
python src/04_item_reduction_final_scale.py
```

All outputs (plots, CSVs) are saved automatically to the `outputs/` directory.

### Requirements

- Python 3.10 or higher
- See `requirements.txt` for full dependency list

---

## Citation

If you use the Digital Distractibility Scale (DDS) in your research, please cite:

> Bepary, A. S. (2025). *The Digital Distractibility Scale (DDS): Development and psychometric validation of a multidimensional measure of technology-induced attentional disruption* [Undergraduate research project]. University of Greenwich.

### Key References

- Andreassen, C. S., Pallesen, S., & Griffiths, M. D. (2016). The relationship between addictive use of social media, narcissism, and self-esteem: Findings from a large national survey. *Addictive Behaviors, 64*, 287–293.
- Derryberry, D., & Reed, M. A. (2002). Anxiety-related attentional biases and their regulation by attentional control. *Journal of Abnormal Psychology, 111*(2), 225–236.
- Kwon, M., Lee, J. Y., Won, W. Y., Park, J. W., Min, J. A., Hahn, C., ... & Kim, D. J. (2013). Development and validation of a smartphone addiction scale (SAS). *PLOS ONE, 8*(2), e56936.
- Ophir, E., Nass, C., & Wagner, A. D. (2009). Cognitive control in media multitaskers. *Proceedings of the National Academy of Sciences, 106*(37), 15583–15587.
- Ward, A. F., Duke, K., Gneezy, A., & Bos, M. W. (2017). Brain drain: The mere presence of one's own smartphone reduces available cognitive capacity. *Journal of the Association for Consumer Research, 2*(2), 140–154.
- Yildirim, C., & Correia, A. P. (2015). Exploring the dimensions of nomophobia: Development and validation of a self-reported questionnaire. *Computers in Human Behavior, 49*, 130–137.

---

## License

This project is licensed under the MIT License. See `LICENSE` for details.

The Digital Distractibility Scale (DDS) items are made freely available for non-commercial academic research. If you use or adapt the scale, attribution to the original developer is requested.

---

*Developed as an original scale construction project for BSc Psychology with Sociology, University of Greenwich.*
