# 01-03: The Data Mining Process & Ethics

An algorithm is one step in a longer process. Real projects start with a business or research question, spend most of their time getting the data into shape, and end with a decision that affects people. This lesson walks through that process and the ethical questions that come with it, because a model that's accurate but unfair, or built on data used without permission, is a failed project.

---

## The Process, End to End

Different organizations draw it differently (the industry-standard CRISP-DM has six phases), but every version has the same shape:

```text
 ┌──────────────┐   ┌────────────┐   ┌──────────────┐   ┌───────────┐   ┌────────────┐   ┌────────────┐
 │ 1. Understand│──►│ 2. Collect │──►│ 3. Prepare   │──►│ 4. Model  │──►│ 5. Evaluate│──►│ 6. Deploy  │
 │  the problem │   │  the data  │   │  (preprocess)│   │  (mine)   │   │            │   │ & monitor  │
 └──────────────┘   └────────────┘   └──────────────┘   └───────────┘   └─────┬──────┘   └────────────┘
        ▲                                                                     │
        └──────────────── results raise new questions ◄───────────────────────┘
```

| Step | Key questions | Course module |
|------|---------------|---------------|
| 1. Understand the problem | What decision will this support? What does success look like? What does an error cost? | 01 |
| 2. Collect the data | Which sources? What does each attribute mean? What population does it cover? | 02 |
| 3. Prepare the data | Missing values, noise, duplicates; sampling; discretization, encoding, scaling; feature selection | 02–04 |
| 4. Model | Which algorithm fits the task and the data? Which settings? | 05–07, 09–10 |
| 5. Evaluate | How well will it do on new data? Is it better than a trivial baseline? Which errors does it make? | 08 |
| 6. Deploy and monitor | Does it still work as the world changes? Who acts on its output? | 01, 08 |

> [!IMPORTANT]
> Preparation (step 3) commonly takes the majority of the effort in a real project. Skipping it doesn't save time; it moves the problems into the model, where they're harder to find.

### Choosing an algorithm

Step 4 isn't a lottery. The data and the requirements narrow the choice:

| If you need... | Consider |
|----------------|----------|
| A model people can read and audit | Rules (Module 05) or a decision tree (Module 06) |
| Probabilities, speed, many categorical attributes, text | Naive Bayes (Module 07) |
| No training step, irregular class boundaries, small data | k-nearest neighbors (Module 07) |
| A numeric prediction | Linear regression (Module 09) |
| A linear boundary with class probabilities | Logistic regression (Module 09) |
| Complex nonlinear patterns and lots of data | Neural networks (Module 10) |

There's no universally best algorithm. A method that wins on one dataset loses on another, which is why you compare several under a fair evaluation (Module 08 and [Project 12](../04-projects/12-capstone-classification-study/README.md)).

---

## Ethics I: Data About People

Ethical problems appear as soon as the records describe people.

### Anonymization is harder than it looks

Removing names and ID numbers does not make a dataset anonymous. A small set of ordinary attributes is often unique to one person. Studies of US census data have estimated that a large majority of Americans (around 85% in one well-known analysis) can be uniquely identified by **ZIP code, birth date, and sex** alone. Join a "de-identified" medical dataset with a public voter list on those three columns and the names come back.

```text
 "Anonymous" health records          Public voter list
 ZIP    Birth date   Sex   Diagnosis   Name       ZIP    Birth date   Sex
 60601  1971-03-14   F     ...    ◄──► J. Smith   60601  1971-03-14   F
                         join on the quasi-identifiers ─┘
```

Attributes that are harmless alone but identifying together are called **quasi-identifiers**.

### Discrimination, direct and indirect

Data mining is, by design, a way to **discriminate**: to tell groups apart. The question is whether the distinction is legitimate.

- **Direct:** using attributes like sex, religion, or race to decide a loan, a job, or bail is unethical and in many places illegal.
- **Indirect (proxies):** dropping the sensitive column isn't enough. Other attributes can correlate with it. A postal area code may correlate strongly with race; a first name may correlate with sex. A model can rebuild the forbidden attribute from its proxies.
- **Biased history:** a model trained on past human decisions learns those decisions, including their prejudices.

---

## Ethics II: Questions to Ask Every Time

| Question | Why it matters |
|----------|----------------|
| **For what purpose was the data collected?** | Using it for a different purpose may break the promise made to the people in it |
| **Who is permitted access to the data?** | Every extra copy is a privacy and security risk |
| **What conclusions can legitimately be drawn?** | Correlation in observational data is not causation; the sample may not represent everyone |
| **Who is affected by errors?** | A false positive in fraud detection freezes an innocent person's card |
| **Can the decision be explained and appealed?** | People denied a loan or a job deserve a reason |

Results should carry **caveats**: the conditions and limitations under which they hold ("trained on customers from 2020–2024 in three regions; not validated for new markets"). Purely statistical arguments are never sufficient on their own; someone has to judge whether acting on the pattern is fair and sensible.

> [!WARNING]
> "The algorithm decided" is not an excuse. People choose the data, the target, the attributes, and how the output is used, and they're accountable for all four.

---

## Quick Reference

| Concept | One-line definition |
|---------|---------------------|
| Data mining process | Understand → collect → prepare → model → evaluate → deploy, iterated |
| CRISP-DM | A widely used six-phase industry version of that process |
| Quasi-identifier | Ordinary attributes that identify a person in combination (ZIP, birth date, sex) |
| Re-identification | Recovering identities from "anonymized" data by joining datasets |
| Proxy attribute | A permitted attribute that correlates with a sensitive one |
| Caveat | A stated condition or limitation attached to a result |

## Common Mistakes

- Jumping straight to the algorithm before understanding the question and the data.
- Believing that deleting names makes data anonymous.
- Removing a sensitive attribute and assuming the model can no longer discriminate on it.
- Reporting a pattern without the caveats about where and when it holds.
- Deploying a model and never checking it again; the world (and the data) drifts.

---

> **Exercises:** [01 · Foundations exercises](../02-exercises/01-foundations-exe.md)
>
> **Quiz:** [Module 01 quiz](https://ijk37.com/machine-learning/03-quiz/quiz.html?topic=01)

---

⬅️ Previous: [01-02: Data Mining Tasks](01-02-data-mining-tasks.md)  
➡️ Next: [02-01: Attributes & Measurement Scales](02-01-attributes-and-scales.md)
