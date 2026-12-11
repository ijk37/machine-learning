// ============================================================================
//  Machine Learning · Quiz Data
//  data.js                  →  TOPICS list, QUIZ_CONFIG, and Module 01 questions
//  data-02.js … data-10.js  →  Modules 02–10
//  data-mixed-1.js … -3.js  →  3 cumulative mixed quizzes
//
//  Question format:
//    { q: "...", options: ["A","B","C","D"], answer: <0-based index>,
//      explain: "why the correct option is correct" }
// ============================================================================

const TOPICS = [
  { id: "01", title: "Foundations of Data Mining" },
  { id: "02", title: "Data & Data Quality" },
  { id: "03", title: "Data Preprocessing" },
  { id: "04", title: "Similarity & Distance" },
  { id: "05", title: "Rule-Based Classification" },
  { id: "06", title: "Decision Trees" },
  { id: "07", title: "Bayes & Nearest Neighbors" },
  { id: "08", title: "Evaluation & Overfitting" },
  { id: "09", title: "Regression & Linear Models" },
  { id: "10", title: "Neural Networks & Deep Learning" },
  { id: "mixed-1", title: "Mixed 1 · Data (Modules 01–04)" },
  { id: "mixed-2", title: "Mixed 2 · Classification & Evaluation (Modules 05–08)" },
  { id: "mixed-3", title: "Mixed 3 · Comprehensive Review (All Modules)" },
];

// ── Quiz sizing ─────────────────────────────────────────────────────────────
// Each attempt draws a RANDOM subset of this many questions from the topic
// pool (re-picked on every retry). If a pool is smaller than the configured
// size, the whole pool is used. Override per attempt with a ?n= URL parameter.
const QUIZ_CONFIG = {
  defaultAttempt: 15,        // every module: 15 random questions per attempt
  attempt: {
    "mixed-1": 30,
    "mixed-2": 30,
    "mixed-3": 40,
  },
};

// How many questions a given topic shows per attempt (capped at pool size).
function attemptSizeFor(topicId, poolLen) {
  const cfg = (QUIZ_CONFIG.attempt && QUIZ_CONFIG.attempt[topicId]) || QUIZ_CONFIG.defaultAttempt;
  return Math.min(cfg, poolLen);
}

const QUESTIONS = {};

// ── Module 01 — Foundations of Data Mining ──────────────────────────────────
QUESTIONS["01"] = [
  { q: "Which of these activities is data mining?",
    options: ["Looking up a customer's record by its ID", "Sorting last month's sales by region", "Counting yesterday's website visits", "Discovering which purchase patterns predict that a customer will cancel"],
    answer: 3, explain: "Data mining discovers non-trivial, previously unknown, useful patterns. Look-ups, sorts, and counts are ordinary queries." },
  { q: "Which three words capture the usual definition of data mining?",
    options: ["Fast, cheap, automatic", "Non-trivial, previously unknown, potentially useful", "Large, relational, structured", "Accurate, complete, visual"],
    answer: 1, explain: "Data mining is the non-trivial extraction of implicit, previously unknown, and potentially useful information from data." },
  { q: "Data mining sits where four older fields meet. Which list names them?",
    options: ["Statistics, machine learning/AI, pattern recognition, database systems", "Physics, chemistry, biology, geology", "Accounting, marketing, finance, law", "Networking, cryptography, compilers, operating systems"],
    answer: 0, explain: "Statistics brings uncertainty and testing, machine learning brings learning algorithms, pattern recognition brings classification methods, and databases bring scale." },
  { q: "Historically, statistics tested a stated hypothesis. What did machine learning do instead?",
    options: ["Searched a space of possible hypotheses for the one that best fits the data", "Ignored the data", "Worked only on images", "Required a relational database"],
    answer: 0, explain: "Machine learning searches many candidate hypotheses (models) and keeps the best fit, which is also why it's prone to spurious patterns." },
  { q: "In machine learning, a 'model' is best described as:",
    options: ["A function ŷ = f(x) whose parameters are learned from data", "The raw table of training records", "A chart that summarizes the data", "The schema of the database"],
    answer: 0, explain: "A model maps attribute values x to a prediction ŷ; training sets its parameters from examples." },
  { q: "What does 'generalization' mean?",
    options: ["Fitting the training data perfectly", "Performing well on new, unseen records", "Using as many attributes as possible", "Summarizing data with averages"],
    answer: 1, explain: "The goal is performance on data the model has never seen. A perfect fit to the training data can generalize badly." },
  { q: "'Pregnant patients are female' holds 100% of the time in a hospital database. Why is it a poor mined pattern?",
    options: ["It's spurious", "It's obvious, so it isn't interesting", "It comes from missing data", "It's too complex to use"],
    answer: 1, explain: "Accuracy isn't enough: a useful pattern must also be previously unknown. This one tells nobody anything new." },
  { q: "An algorithm tries thousands of candidate rules and reports the best one, which then fails on new data. What happened?",
    options: ["A data entry error", "Underfitting", "It found a spurious pattern: with enough candidates, some fit the sample by chance", "The algorithm was a lazy learner"],
    answer: 2, explain: "This is the multiple comparison problem: searching many hypotheses guarantees some lucky fits that don't hold up." },
  { q: "A sensor writes 0 whenever it fails. What risk does that create?",
    options: ["The data becomes sparse", "The attribute becomes ordinal", "The 0s look like real measurements and distort any pattern learned from them", "None: algorithms ignore zeros automatically"],
    answer: 2, explain: "Garbled values become garbled patterns. Placeholder zeros must be recoded as missing before mining." },
  { q: "Predicting the sale price of a house is which task?",
    options: ["Classification", "Regression", "Clustering", "Association analysis"],
    answer: 1, explain: "The target is a number, so it's regression. Classification predicts a category." },
  { q: "Grouping customers into segments when no segment labels exist is:",
    options: ["Classification", "Regression", "Clustering", "Anomaly detection"],
    answer: 2, explain: "With no target to learn from, finding natural groups is clustering, a descriptive and unsupervised task." },
  { q: "Finding which items are frequently bought together is:",
    options: ["Regression", "Classification", "Clustering", "Association analysis"],
    answer: 3, explain: "Association analysis finds co-occurrence patterns such as 'customers who buy flour often buy sugar'." },
  { q: "Flagging card transactions that look unlike a customer's normal behavior is:",
    options: ["Anomaly detection", "Regression", "Association analysis", "Data cleaning"],
    answer: 0, explain: "Anomaly detection looks for records that differ markedly from the rest; fraud detection is the classic example." },
  { q: "Which two tasks are predictive?",
    options: ["Clustering and association analysis", "Clustering and anomaly detection", "Association analysis and regression", "Classification and regression"],
    answer: 3, explain: "Predictive tasks learn to output a target value: a category (classification) or a number (regression)." },
  { q: "What does supervised learning require that unsupervised learning doesn't?",
    options: ["More than one attribute", "Numeric attributes only", "A labeled target value in the training data", "A database server"],
    answer: 2, explain: "Supervised methods learn from examples whose correct answer (the label) is known." },
  { q: "Which of these is unsupervised?",
    options: ["Filtering spam using emails labeled spam or not spam", "Predicting tomorrow's temperature from labeled past readings", "Grouping news articles by topic with no topic list", "Predicting loan default from past repayment outcomes"],
    answer: 2, explain: "Only the news grouping has no labels to learn from; it's clustering." },
  { q: "What distinguishes classification from regression?",
    options: ["The size of the dataset", "Whether the attributes are numeric", "The type of target: a category versus a number", "Whether a computer is used"],
    answer: 2, explain: "Both are predictive and supervised; they differ only in whether the target is categorical or numeric." },
  { q: "Which classifier is a lazy learner?",
    options: ["k-nearest neighbors", "Decision tree", "Naive Bayes", "Neural network"],
    answer: 0, explain: "k-NN stores the training data and does all its work at prediction time. The others build a model up front (eager)." },
  { q: "Compared with eager learners, lazy learners are typically:",
    options: ["Slow to train and fast to predict", "Fast to train and slow to predict", "Slow at both", "Fast at both"],
    answer: 1, explain: "'Training' just stores the data; every prediction compares the query with the stored records." },
  { q: "Which step of a data mining project commonly takes the majority of the effort?",
    options: ["Preparing the data", "Understanding the problem", "Deploying the model", "Writing the final report"],
    answer: 0, explain: "Cleaning, recoding, sampling, and transforming the data usually dominate a real project." },
  { q: "CRISP-DM is:",
    options: ["A clustering algorithm", "A data privacy law", "A widely used six-phase industry process for data mining projects", "A kind of decision tree"],
    answer: 2, explain: "CRISP-DM is the cross-industry standard process: an iterated cycle from business understanding to deployment." },
  { q: "Which order matches the data mining process?",
    options: ["Model → collect → evaluate → prepare → deploy", "Collect → model → deploy → evaluate", "Understand → collect → prepare → model → evaluate → deploy", "Prepare → understand → deploy → model"],
    answer: 2, explain: "The process runs from the business question to deployment, and results often send you back to the start." },
  { q: "Loan officers must be able to read and audit the model. Which family fits best?",
    options: ["A deep neural network", "k-nearest neighbors", "Rules or a decision tree", "Clustering"],
    answer: 2, explain: "Rules and trees can be read line by line; networks and k-NN offer little explanation of individual decisions." },
  { q: "There's no universally best learning algorithm. What should a practitioner do about it?",
    options: ["Compare several methods under a fair evaluation", "Always use a neural network", "Use whichever trains fastest", "Use the method from the last project"],
    answer: 0, explain: "A method that wins on one dataset loses on another, so candidates are compared with the same honest evaluation." },
  { q: "What is a quasi-identifier?",
    options: ["An encrypted customer ID", "Ordinary attributes that identify a person in combination, such as ZIP code, birth date, and sex", "A database primary key", "A random token assigned to each record"],
    answer: 1, explain: "No single one of these identifies a person, but together they often do, which defeats naive anonymization." },
  { q: "Re-identification means:",
    options: ["Assigning new IDs to records", "Recovering identities from 'anonymized' data by joining it with other datasets", "Removing duplicate records", "Encrypting names"],
    answer: 1, explain: "Linking an anonymized table to a public one on shared quasi-identifiers can reveal who each record belongs to." },
  { q: "A lender removes 'race' from its data but keeps ZIP code, which correlates strongly with race. What's the problem?",
    options: ["ZIP code is nominal, so it can't be used", "Removing race makes the model illegal", "There's no problem once race is removed", "ZIP code acts as a proxy attribute, so indirect discrimination is still possible"],
    answer: 3, explain: "A permitted attribute that correlates with a sensitive one can reproduce the same unfair decisions." },
  { q: "Removing names and ID numbers from a dataset:",
    options: ["Always makes the data anonymous", "Makes the data useless for mining", "Isn't enough on its own to guarantee anonymity", "Is needed only for numeric data"],
    answer: 2, explain: "The remaining quasi-identifiers can still single people out." },
  { q: "In a data mining report, a caveat is:",
    options: ["A chart of the results", "A stated condition or limitation attached to a result", "A hidden attribute", "A type of learning algorithm"],
    answer: 1, explain: "Caveats tell readers when a result may not apply: the population covered, the time period, known data problems." },
  { q: "A churn model is 85% accurate, and 85% of customers in the test data didn't churn. What should it be compared with?",
    options: ["A random number generator", "The majority-class baseline, which also scores 85% by predicting 'no churn' for everyone", "Last year's revenue", "The number of attributes"],
    answer: 1, explain: "The trivial ZeroR baseline matches the model's accuracy, so the model may have learned nothing about churners." },
  { q: "In a classification dataset, the 'label' (class or target) is:",
    options: ["The name of an attribute", "The value the predictive model tries to output", "The record's ID", "A cluster found in the data"],
    answer: 1, explain: "Attributes describe each record; the label is what the model learns to predict." },
  { q: "An 'attribute' (also called a feature) is:",
    options: ["One row of the table", "The output of the model", "A database index", "A property that describes each record"],
    answer: 3, explain: "Each column of a data table is an attribute; each row is a record (object)." },
];
