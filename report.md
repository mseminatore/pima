---
title: "An Analysis of the Pima Indian Diabetes Dataset"
author: Mark Seminatore
date: `{clay} Date now format("%m-%d-%Y")`
---

# Introduction

This is a report summarizing a data analysis conducted on a benchmark machine learning
dataset used to predict whether a patient has diabetes based on a collection
of diagnostic measurements. Originally compiled by the National Institute of 
Diabetes and Digestive and Kidney Diseases (NIDDK), it contains data for **768** 
female patients, aged 21 and older, of Pima Indian heritage living near Phoenix, Arizona. 

>Note: The dataset for this analysis was sourced from 
>[Kaggle.com](https://www.kaggle.com/datasets/kumargh/pimaindiansdiabetescsv).

# Analysis Tools

The analysis was completed using a Neural Network written in the [Clay](https://github.com/mseminatore/clay) programming language. Clay is a new prototype-based, pure Object-Oriented language. It can run interpretively, like Python, but can also compile to native code for distribution and faster execution. This allows for rapid iteration and analysis of data. Clay has a growing collection of packages that are useful for training models and conducting data analysis. 

> The Clay language shares many traits with Smalltalk and Io.

The Neural Network framework used for this project is called [Clay-ann](https://github.com/mseminatore/clay-ann). Clay-ann is ann add-on `brick` (a Clay package). Clay-ann is a native code brick that wraps the C artificial neural network library [libann](https://github.com/mseminatore/ann).

The data is loaded, explored and cleaned with the [Clay-dataframe](https://github.com/mseminatore/clay-dataframe) brick, which holds a table as named, typed columns that can be selected, filtered, grouped, summarized and plotted, much like Python's pandas.

The network is scored, and compared with simpler models, with the [Clay-learn](https://github.com/mseminatore/clay-learn) brick, which brings the rest of a machine learning toolkit, in the spirit of Python's scikit-learn: metrics, cross-validation, grid search and classical models such as k-nearest neighbours and logistic regression. Its companion brick [Clay-learn-native](https://github.com/mseminatore/clay-learn-native) does the heavy loops of k-nearest neighbours and of fitting logistic regression in C, with exactly the same results, which makes the model comparison below run in seconds.

This report was generated using the [Clay-knit](https://github.com/mseminatore/clay-knit) brick, which in turn uses the [Clay-pdf](https://github.com/mseminatore/clay-pdf) and [Clay-plot](https://github.com/mseminatore/clay-plot) bricks. `Knitting` reports is a concept inspired by the R programming language where a markdown file contains snippets of code that are intermixed with text narrative. The code is executed in chunks with the output visible and available for generating inline tables and figures.

# The Dataset

The Pima dataset describes the medical records for a sampling of Pima Indians. For each patient it records a number of diagnostic features and whether or not they had an onset of diabetes within five years.

The dataset contains a total of 8 real-valued features, and one class variable (0: negative and 1: positive for diabetes). Below, we setup the project in Clay, naming the 8 features provided in the dataset:

```clay
// import the Clay-ann, Clay-dataframe and Clay-learn bricks (learn-native: Clay-learn's C kernel)
import("ann")
import("dataframe")
import("learn")
import("learn-native")

// name the feature columns
features = [
    "Preg",
    "Gluc",
    "BP",
    "Skin",
    "Insulin",
    "BMI",
    "Pedigree",
    "Age"
]

// save the count of features for later
feature_count = features length

// columns where 0 means "missing". 0 is a legitimate value for Preg, and
// Pedigree/Age are never 0.
missingCols = ["Gluc", "BP", "Skin", "Insulin", "BMI"]
```

The units and detailed descriptions of these features are shown in @tbl-features below. Of these, only the number of pregnancies can validly be `0`. For all others, a `0` value marks missing data.

## Loading the dataset

The complete dataset is quite small and is stored in a single .csv file of approximately 23 KBytes, with no header line. Feature data is in the first 8 columns. The output class is the 9th column, which we name `Outcome`.

| Col | Name | Description |
|-----|------|-------------|
|1| preg | Number of times pregnant |
|2| gluc | Plasma glucose concentration 2 hours into an oral glucose tolerance test |
|3| BP | Diastolic blood pressure (mm Hg) |
|4| skin | Triceps skin fold thickness (mm) |
|5| test | 2-Hour serum insulin (mu U/ml) |
|6| BMI | Body mass index (weight in kg/(height in m)^2) |
|7| pedi | Diabetes pedigree function |
|8| age | Age (years) |
|9| class| 0 = no Diabetes, 1 = Diabetes
Table: Feature labels. {#tbl-features}

We can load the full dataset into a table using just one line of Clay. Each column's type (integer or real) is worked out from its values:

```clay
    // load the Pima dataset, naming the columns
    "Loading Pima dataset..." println
    data = DataFrame readCsv("data/pima-indians-diabetes.csv", #{header: false, names: features + ["Outcome"]})

    "Data loaded with ${data cols} cols and ${data rows} rows" println
    data head println
```

## Explore dataset characteristics

### Output class balance

The first thing to note from the data is how well the two output classes are balanced. A significant imbalance in training examples can skew the results. As @fig-balance shows, there are 500 negative and 268 positive patients. Therefore, a model that always predicted "no diabetes" would already be right about 65% of the time in predicting test results. As a result, the final accuracy should be judged against that baseline. Specifically, a trained model must exceed 65% accuracy to demonstrate meaningful learning of data signals

Below are the few lines of Clay code required to generate an output class histogram. Grouping the rows by `Outcome` counts each class:

```{clay #fig-balance caption="Number of patients in each class."}
// rows per class, in class order (0, then 1)
class_counts = (data groupBy("Outcome") size) col("size") toArray

Plot figure(#{figsize: [4, 3.5]})
class_bars = Plot bar(["No diabetes", "Diabetes"], class_counts, #{color: ["steelblue", "tomato"]})

Plot barLabel(class_bars, #{fmt: "%d"})
Plot ylabel("Patients")
Plot title("Classes are not balanced")
```

### Check for missing data

The next step in analyzing a dataset is to check for missing (or malformed) data. Missing data might be zero/nan/inf values, empty strings, or null values. Training with missing data can skew results and even cause crashes. A visual inspection of this small dataset shows missing values marked by zero values. 

> Note: A larger dataset would require a more in-depth scan of the data for missing or invalid entries.

Given this, another few lines of Clay code provides a histogram of missing values by feature. Comparing a column with `eq(0)` gives a column of true/false values, and its `sum` counts the trues:

```{clay #fig-zeros caption="Number of 0 entries in each feature column."}
zeros = features map { |name| ((data col(name)) eq(0)) sum }

Plot figure(#{figsize: [7, 3.5]})
bars = Plot bar(features, zeros, #{color: "steelblue"})
Plot barLabel(bars, #{fmt: "%d"})
Plot ylabel("Rows with 0")
Plot title("Missing data by feature")
```

As @fig-zeros below demonstrates, there are a number of missing data entries. These missing entries must be dealt with before training to avoid skewing the results.

This shows that the Insulin column is missing the most data with `{clay} zeros at(features indexOf("Insulin"))` empty rows. That represents `{clay} Math round(zeros at(features indexOf("Insulin")) * 100.0 / (data rows))`% of all rows. We can also see that Skin thickness is also missing `{clay} zeros at(features indexOf("Skin"))` rows of data.

### Feature space distribution

It is also useful to have an understanding of the overall data distribution of each feature. A feature data histogram (raw, before cleaning) is shown in @fig-hist. 

> Note: The spikes at 0 in Glucose, BloodPressure, SkinThickness, Insulin and BMI are the missing values.

Once again, just a few lines of Clay code are required to build this view into the dataset: 

```{clay #fig-hist caption="Distribution of each feature before cleaning."}
[hist_fig, hist_axs] = Plot subplots(2, 4, #{figsize: [9, 4.5]})

feature_count times { |i|
    hist_ax = (hist_axs at(i / 4)) at(i % 4)
    data plot("hist", #{y: features at(i), bins: 20, color: "steelblue", ax: hist_ax})
    hist_ax title(features at(i), #{fontsize: 9})
}
```

We can also split the same distributions by class outcome as in @fig-byclass. This figure shows which features actually separate the two groups. Here the zeros that mean "missing" are first replaced with `nil`, the dataframe's marker for a missing value, so they are left out. Glucose, and to a lesser degree BMI and Age, shift clearly to the right for diabetic patients, while BloodPressure and SkinThickness barely differ.

```{clay #fig-byclass caption="Feature distributions by outcome (missing values excluded)."}
// mark the missing values, then take the rows of each class
marked = data replace(0, nil, #{cols: missingCols})
cls_neg = marked where(marked col("Outcome") eq(0))
cls_pos = marked where(marked col("Outcome") eq(1))

[cls_fig, cls_axs] = Plot subplots(2, 4, #{figsize: [9, 4.5]})

feature_count times { |i|
    cls_ax = (cls_axs at(i / 4)) at(i % 4)
    name = features at(i)
    cls_ax hist((cls_neg col(name)) dropNil toArray, 15, #{color: "steelblue", alpha: 0.6, label: "No diabetes"})
    cls_ax hist((cls_pos col(name)) dropNil toArray, 15, #{color: "tomato", alpha: 0.6, label: "Diabetes"})
    cls_ax title(name, #{fontsize: 9})
    (i == 0) ifTrue { cls_ax legend(#{fontsize: 7}) }
}
```

## Cleaning the data

To analyze the dataset, given many missing values, we need to either drop those rows (losing precious data from such a small dataset), or better, find some way to replace the missing data.

One way to replace, or impute, missing data is to fill empty data columns with the column mean, median or mode. Complex analsyis could also be done to synthesize missing values as a function of existing row values. This analysis explored several options and selected the mean.

The helper below does the imputing. Because the missing values are already marked as `nil`, the training split's column `mean` skips them, and `fillNil` puts those means in their place. The means come from the training split only, so nothing leaks in from the validation and test sets.

```clay
    // fill the missing values of every split with the training split's
    // column means
    clean = { |train_data, val_data, test_data|
        "Cleaning data (impute missing values)..." println

        // the mean of each column with missing values (nil is skipped)
        means = train_data select(missingCols) mean
        "Column means: ${means}" println

        [train_data fillNil(means), val_data fillNil(means), test_data fillNil(means)]
    }
```

## Splitting the data

Now that we have a method for cleaning the data, we can split the full dataset into cleaned **training**, **validation** and **testing** groups. The rows are shuffled first (with a fixed random seed, so the report gives the same results every time it is built), because the split otherwise takes the rows in the order they appear in the file. We use an 80/10/10 split for this analysis. A 70/20/10 split could also have been used. Given the limited data size, more training data was prioritized.

The shuffle uses Clay-ann's random number generator, the same one that sets the network's starting weights, so a single seed makes the whole analysis repeatable. Shuffling a one-column table of row numbers gives the new row order, and `take` puts the frame's rows in that order.

Finally, `toAnn` turns each split into the inputs (the 8 features) and targets (`Outcome`) that the network trains on, as Clay-ann tables. The inputs are then standardized (z-scored) to mean 0 and standard deviation 1, again with the training split's statistics. Clay-ann's tables do this in double precision.

```clay
    // seed the random number generator so the shuffle, the weight initialization and the
    // per-epoch shuffling in training are repeatable
    Ann seed(42)

    // shuffle, then split into 80% train, 10% validation (early stopping), 10% test.
    // (split alone takes the rows in file order, so shuffle first.)
    split = { |frame|
        order = ((AnnData fromArray((0..(frame rows - 1)) map { |i| [i] })) shuffle toArray) map { |r| (r at(0)) toInt }
        [train_data, rest] = (frame take(order)) split(0.8)
        [val_data, test_data] = rest split(0.5)
        [train_data, val_data, test_data]
    }

    [train_data, val_data, test_data] = split(marked)
    [train_data, val_data, test_data] = clean(train_data, val_data, test_data)

    // inputs and targets as Clay-ann tables
    toTables = { |frame|
        (frame toAnn(#{label: "Outcome", features: features})) map { |rows| AnnData fromArray(rows) }
    }
    [x_train, y_train] = toTables(train_data)
    [x_val, y_val] = toTables(val_data)
    [x_test, y_test] = toTables(test_data)

    // z-score the inputs, (x - mean) / std, with the training split's statistics
    mu = x_train mean
    sigma = x_train std
    x_train = x_train standardize(mu, sigma)
    x_val = x_val standardize(mu, sigma)
    x_test = x_test standardize(mu, sigma)
```

## Feature correlations

Before investing in modelling and training, it helps to gain an understanding of how the features relate to each other and to the outcome. @fig-corr shows the Pearson correlation of every pair of columns in the imputed training data (the last row and column is the diabetes outcome). Each column's mean and standard deviation come from the frame, and the products of the deviations from the means are summed over the rows. From this view, we can see that measured blood glucose levels has, by far, the strongest link with the outcome, and that several features move together (age and pregnancies, skin thickness and BMI).

```{clay #fig-corr caption="Correlation matrix of the features and the outcome (training split)."}
corr_names = features + ["Outcome"]
corr_n = corr_names size
corr_count = train_data rows

// each column's mean and standard deviation (over all corr_count rows, as Pearson's r needs)
corr_mean = train_data mean
corr_sd = train_data std(0)

// each column minus its mean
corr_dev = corr_names map { |name| (train_data col(name) - corr_mean get(name)) toArray }

corr_matrix = []
corr_n times { |a|
    line = []

    corr_n times { |b|
        cov = 0
        da = corr_dev at(a)
        db = corr_dev at(b)
        corr_count times { |r| cov = cov + (da at(r)) * (db at(r)) }
        line push((cov / corr_count) / ((corr_sd get(corr_names at(a))) * (corr_sd get(corr_names at(b)))))
    }

    corr_matrix push(line)
}

Plot figure(#{figsize: [7, 6]})
corr_image = Plot imshow(corr_matrix, #{cmap: "coolwarm", vmin: -1, vmax: 1})
Plot colorbar(corr_image, #{label: "Pearson r"})
Plot xticks([0, 1, 2, 3, 4, 5, 6, 7, 8], corr_names, #{rotation: 45})
Plot yticks([0, 1, 2, 3, 4, 5, 6, 7, 8], corr_names)

corr_n times { |a|

    corr_n times { |b|
        Plot text(b, a, (Math round((corr_matrix at(a) at(b)) * 100) / 100.0) toString, #{ha: "center", va: "center", fontsize: 7})
    }
}

Plot title("Feature correlations")
```

# Neural Network Model

Given the 8 input features and 1 output class, and a presumption that the problem was linear-logistic, a simple dense network model was chosen. Since this is a single-class output predictor, the loss function was set to `cross_entropy`, which for a single output node `libann` treats as `Binary Cross Entropy`.

For reference, the loss function for Binary Cross Entropy is:

$$BCE = -\frac{1}{N} \sum_{i=1}^{N} [ y_i \log(p_i) + (1 - y_i) \log(1 - p_i) ]$$

## Model details

As we've seen, this dataset is not large, or particularly complex. Thus, a deep NN is not necessary, and only a few small hidden layers will be used. Given the limited dataset size, it is likely that an even smaller model might converge as well or better due to the possibility of over-fitting such a small dataset.

> In general the number of parameters in a model should be smaller than the dataset
> size to avoid over-training and to force generalized learning.

The following properties were used to configure the network model:

- Validation data with `EarlyStopping` with a `patience` of 10 epochs
- The `Adam` optimizer with the default learning rate of 0.001
- Input layer with 8 nodes (node per feature)
- Two (2) dense hidden layers with 16 and 8 nodes and **ReLU** activation
- A single dense output layer with **Sigmoid** activation

Using Clay-ann the code to creat this model looks like this:

```clay
    net = Ann network(#{"earlyStopping": 10, "loss": "cross_entropy", "quiet": true})
    net input(feature_count)
    net dense(feature_count * 2, "relu")
    net dense(feature_count, "relu")
    net output(1, "sigmoid")

    net summary println
```

As can be seen from the model summary above, the total parameter count of our model is modest at 289 total parameters, which is well below the 614 rows of training data. Such a small model trains very quickly on modern hardware.

## Training

Having cleaned the data, and defined our network model, it is time to train against the data. Note that a validation dataset was used to determine how well the model performs against data it has not seen. Providing validation data also enables early-stopping. When the network finds that validation loss fails to improve over a number of epochs, training halts, and the network weights are restored to the best values.

```clay
    // the network's predictions, 0 or 1, thresholding the sigmoid output at 0.5.
    // (net accuracy() argmaxes over output columns, which is always "class 0" with a single output.)
    predict01 = { |x| ((net predictBatch(x)) toArray) map { |p| ((p at(0)) >= 0.5) ifTrue { 1 } ifFalse { 0 } } }

    // fraction of rows classified correctly
    accuracy = { |x, y| Learn accuracy(y, predict01(x)) }

    train = { |x_train, y_train, x_val, y_val|
        net validation(x_val, y_val)
        net train(x_train, y_train)
    }

    // train on the data
    train(x_train, y_train, x_val, y_val)

    // report results
    "Training completed" println
    "------------------" println
    "Training accuracy:   ${accuracy(x_train, y_train) * 100}%" println
    "Validation accuracy: ${accuracy(x_val, y_val) * 100}%" println
    "Test accuracy:       ${accuracy(x_test, y_test) * 100}%" println

```

## Learning curve

As @fig-learn below shows, the training loss continues to show improvement. However, we can also see that the validation loss begins to level out at around epoch 60. This is a clear indication of the start of over-training, and that the network is beginning to memorize the training data. Early stopping ended training after `{clay} net epochsTrained` epochs and restored the weights from epoch `{clay} net bestEpoch`, where the validation loss was lowest.

```{clay #fig-learn caption="Learning curve."}
    history = net history

    Plot learningCurve(history)
    Plot title("Learning curve")
```

# Results

The test split (10% of the total rows) was held out of both training and early stopping, so the figures below are an honest estimate of how the model performs on unseen patients. The network's output is a probability, thresholded at 0.5 to make a prediction.

## Confusion matrix

@fig-confusion counts the test predictions against the true outcomes. For a screening task like this, the false negatives (diabetic patients the model misses, bottom left) matter more than the raw accuracy.

```{clay #fig-confusion caption="Confusion matrix on the test split (rows: actual, columns: predicted)."}
test_probs = (net predictBatch(x_test)) toArray
test_truth = y_test toArray

// rows: actual 0, 1; columns: predicted 0, 1
cm = (Learn confusionMatrix(test_truth, predict01(x_test))) get("matrix")
tn = (cm at(0)) at(0)
fp = (cm at(0)) at(1)
fn = (cm at(1)) at(0)
tp = (cm at(1)) at(1)

Plot figure(#{figsize: [4.5, 4]})
Plot confusionMatrix([[tn, fp], [fn, tp]], #{labels: ["No diabetes", "Diabetes"], title: "Test set"})
```

On this split the model classifies `{clay} tn + tp` of the `{clay} tn + fp + fn + tp` test patients correctly (`{clay} Math round((tn + tp) * 1000.0 / (tn + fp + fn + tp)) / 10`%), against a baseline of `{clay} Math round((tn + fp) * 1000.0 / (tn + fp + fn + tp)) / 10`% for always answering "no diabetes". But it misses `{clay} fn` of the `{clay} fn + tp` diabetic patients (`{clay} Math round(fn * 100.0 / (fn + tp))`%), while only `{clay} fp` of the `{clay} tn + fp` healthy patients are flagged by mistake. For screening, that trade would likely call for a lower threshold than 0.5.

## ROC curve

The confusion matrix depends on the 0.5 threshold. The ROC curve in @fig-roc shows the trade-off between true and false positives at every threshold, and the area under it (AUC) summarizes the model's ability to rank positive patients above negative ones: 0.5 is chance, 1.0 is perfect.

```{clay #fig-roc caption="ROC curve on the test split."}
test_scores = test_probs map { |p| p at(0) }
test_labels = test_truth map { |r| r at(0) }

Plot figure(#{figsize: [5, 4.5]})
roc_result = Plot roc(test_scores, test_labels, #{chance: true, title: "ROC curve"})
```

## Predicted probabilities

@fig-probs splits the test predictions by true outcome. A good model pushes the two groups to opposite ends; the overlap in the middle is where the errors come from, and it is why moving the threshold away from 0.5 trades false negatives for false positives.

```{clay #fig-probs caption="Predicted probability of diabetes on the test split, by true outcome."}
probs_neg = []
probs_pos = []
test_scores size times { |k|
    ((test_labels at(k)) == 1) ifTrue { probs_pos push(test_scores at(k)) } ifFalse { probs_neg push(test_scores at(k)) }
}
Plot figure(#{figsize: [6, 3.5]})
Plot hist(probs_neg, 10, #{range: [0, 1], color: "steelblue", alpha: 0.6, label: "No diabetes"})
Plot hist(probs_pos, 10, #{range: [0, 1], color: "tomato", alpha: 0.6, label: "Diabetes"})
Plot axvline(0.5, #{color: "gray", linestyle: "--"})
Plot xlabel("Predicted probability")
Plot ylabel("Patients")
Plot legend
Plot title("Predicted probabilities")
```

## Feature importance

Which inputs does the network actually rely on? @fig-importance measures it by permutation: each feature's column in the test split is shifted against the outcomes, breaking its link with them, and the drop in accuracy is recorded (averaged over four different shifts). A bigger drop means the model leans on that feature more.

A bar near zero or slightly negative means the model does not use the feature. With only 77 test patients, small differences like these are noise (a shuffle can happen to help by chance), so read the large bars, not the small ones: only Glucose clearly stands out, which agrees with the correlation heatmap. Shuffling any other single feature costs the model little, partly because the features overlap (Insulin and Glucose, or Skin and BMI, carry related information), so the network can lean on the others.

```{clay #fig-importance caption="Permutation importance: accuracy lost when a feature is shuffled (test split)."}
imp_rows = x_test toArray
imp_n = imp_rows size
imp_base = accuracy(x_test, y_test)
imp_shifts = [7, 19, 31, 43]

imp_drops = []
feature_count times { |f|
    total = 0
    imp_shifts each { |shift|
        shifted = []
        imp_n times { |r|
            row = []
            feature_count times { |c|
                src = (c == f) ifTrue { (r + shift) % imp_n } ifFalse { r }
                row push((imp_rows at(src)) at(c))
            }
            shifted push(row)
        }
        total = total + (imp_base - accuracy(AnnData fromArray(shifted), y_test))
    }
    imp_drops push(total / imp_shifts size)
}

Plot figure(#{figsize: [6, 4]})
Plot barh(features, imp_drops, #{color: "steelblue"})
Plot xlabel("Drop in accuracy")
Plot title("Permutation importance")
```

## What the network learned

Finally, @fig-embed projects the test patients to two dimensions with PCA, colored by outcome. On the left are the 8 standardized input features. On the right is the output of the last hidden layer, which is what the network hands to its output neuron. The hidden layer arranges the patients along the direction the network uses to decide: diabetic patients gather toward the left, negative patients toward the right. 

The overlap that remains in the middle in both panels reflects the limit of what these 8 measurements can say about diabetes.

```{clay #fig-embed caption="PCA of the test patients: input features (left) and last hidden layer (right)."}
embed_classes = y_test toArray map { |r| ((r at(0)) == 1) ifTrue { 1 } ifFalse { 0 } }
embed_hidden = (net activations(x_test, -2)) toArray

[embed_fig, embed_axs] = Plot subplots(1, 2, #{figsize: [9, 4]})
embed_axs at(0) embedding(x_test toArray, embed_classes, #{classNames: ["No diabetes", "Diabetes"], s: 14, alpha: 0.7})
embed_axs at(0) title("Input features")
embed_axs at(1) embedding(embed_hidden, embed_classes, #{classNames: ["No diabetes", "Diabetes"], s: 14, alpha: 0.7})
embed_axs at(1) title("Last hidden layer")
```

# Quantization

A model this small is a natural fit for a microcontroller or a phone, where memory and floating-point hardware are scarce. Clay-ann can shrink a trained network in two ways:

- `quantize` makes an **int8** copy of the whole network (weights and activations), so it can run with integer arithmetic alone.
- `weightFormat` stores the hidden layers' weights in **int4**, **ternary** (2 bits: -1, 0 or +1 times a scale) or **binary** (1 bit: ± a scale). The output layer stays float.

Rounding weights this coarsely loses information, so each low-bit format is tested twice: rounded straight after training, and again after 10 more epochs of *quantization-aware* fine-tuning, in which the network trains through the rounded weights and adjusts to them. Every format starts from a fresh copy of the float network trained above, and is scored on the same 77 held-out test patients by accuracy (threshold 0.5) and by ROC AUC.

```clay
    // score a model on the test split: [accuracy, AUC]
    score = { |m|
        q_scores = (x_test toArray) map { |row| (m predict(row)) at(0) }
        q_guesses = q_scores map { |p| (p >= 0.5) ifTrue { 1 } ifFalse { 0 } }
        [Learn accuracy(test_labels, q_guesses), Learn rocAuc(test_labels, q_scores)]
    }

    // the trained float network, saved so each format starts from a copy of it
    q_path = File tempDir + "/pima-float.net"
    net save(q_path)
    q_calib = x_train slice(0, 500)          // rows that set the int8 value ranges

    q_formats = ["float32", "int8", "int4", "ternary", "binary"]
    q_bits = [32, 8, 4, 2, 1]
    q_rounded = [score(net), score(net quantize(q_calib))]
    q_tuned = [nil, nil]

    ["int4", "ternary", "binary"] each { |fmt|
        m = Ann load(q_path)
        m weightFormat(fmt)
        q_rounded push(score(m))
        m fit(x_train, y_train, #{"epochs": 10})
        q_tuned push(score(m))
    }
    File delete(q_path)

    // weights in the two hidden layers (8x16 and 16x8)
    q_weights = feature_count * feature_count * 4

    q_formats size times { |i|
        line = "${q_formats at(i)}: rounded ${q_rounded at(i)}"
        ((q_tuned at(i)) != nil) ifTrue { line = line + ", fine-tuned ${q_tuned at(i)}" }
        line println
    }
```

@fig-quant compares the formats. The hidden layers hold `{clay} q_weights` weights, so they take `{clay} q_weights * 4` bytes as float32, `{clay} q_weights` as int8, `{clay} q_weights / 2` as int4, `{clay} q_weights / 4` as ternary and only `{clay} q_weights / 8` as binary.

```{clay #fig-quant caption="Test accuracy and AUC by weight format, rounded after training and after quantization-aware fine-tuning. The dashed line on the left is the 65% majority-class baseline."}
[q_fig, q_axs] = Plot subplots(1, 2, #{figsize: [9, 3.8]})
q_pos = [0, 1, 2, 3, 4]
q_names = ["Accuracy", "AUC"]

2 times { |j|
    q_ax = q_axs at(j)
    q_ax bar([0, 1, 1.8, 2.8, 3.8], q_rounded map { |s| s at(j) }, #{width: 0.4, color: "steelblue", label: "Rounded"})
    q_ax bar([2.2, 3.2, 4.2], [2, 3, 4] map { |i| (q_tuned at(i)) at(j) }, #{width: 0.4, color: "tomato", label: "Fine-tuned"})
    q_ax xticks(q_pos, q_formats)
    q_ax ylim(0.5, 1)
    q_ax title(q_names at(j))
    (j == 0) ifTrue {
        q_ax axhline(0.65, #{color: "gray", linestyle: "--"})
        q_ax legend(#{fontsize: 8})
    }
}
```

The int8 network scores the same as the float one: 8 bits are plenty for these weights, so int8 cuts the weights to a quarter of their size for free. The lower-bit formats hold up too. Rounded straight after training, int4 and ternary lose a little AUC, which fine-tuning mostly gets back. Binary weights lose nothing measurable here: with the hidden layers in just 32 bytes, the binary network scores as well as the float one, and after fine-tuning nominally better.

With only 77 test patients, one patient is 1.3 points of accuracy, so differences of a point or two between formats, including binary edging out float32, are noise and not a real gain. What the figure does show is that this small problem leaves a lot of slack in the weights: even a hidden layer of ±1 values and one scale per layer keeps the test AUC at about the level of the float network, and well above the 65% baseline. A larger network or a harder problem would likely be less forgiving.

# Comparing Models

The test split used so far is small: with only 77 patients, one patient is 1.3 points of accuracy, so a different shuffle could move the results by several points. And the network is only one of the models that could be used. To judge whether it earns its keep, this section compares it with three simpler models, on the same footing, using the [Clay-learn](https://github.com/mseminatore/clay-learn) brick:

- A **baseline** that ignores the measurements and always predicts the most common class, "no diabetes". This is the 65% bar from @fig-balance, and the score any model must beat.
- **Logistic regression**, which learns a weight for each measurement and turns their weighted sum into a probability of diabetes. It is the standard first model for a yes/no outcome like this one, and its weights can be read directly.
- **k-nearest neighbours** (k-NN), which predicts the outcome most common among the *k* training patients whose measurements are closest. It has no weights to train: its only choices are *k*, and whether nearer patients count more.
- The **network** from above, with the same layers, trained for the `{clay} net bestEpoch` epochs that early stopping chose.

Instead of one split, each model is scored by **5-fold stratified cross-validation** over all 768 patients. The patients are dealt into 5 folds, each with the same balance of classes, and each model is trained 5 times: on 4 of the folds, then tested on the fifth. Every patient is a test patient exactly once, and the spread of the 5 scores shows how much the result depends on which patients were held out.

The cleaning has to happen inside each fold, from that fold's training rows only, or the test rows' statistics would leak into training. Clay-learn does this with a `pipeline`: the imputing and standardizing steps are fitted on each fold's training rows, then applied to its test rows. The imputing step fills each missing value with its column's mean, as the cleaning above does. Clay-learn has a k-NN imputer, but a mean imputer takes only a few lines, since any object with `fit` and `transform` can be a step in a pipeline:

```clay
// every patient as a row of the 8 features (nil where missing), and the outcomes
cv_columns = features map { |name| (marked col(name)) toArray }
x_all = (0..(marked rows - 1)) map { |i| cv_columns map { |c| c at(i) } }
y_all = (marked col("Outcome")) toArray

// a pipeline step that fills each nil with its column's mean over the rows
// it was fitted on
MeanImputer = Object clone {
    means = nil
    fit(x) {
        means = (0..((x at(0)) size - 1)) map { |j|
            vals = (x map { |r| r at(j) }) filter { |v| v != nil }
            (vals reduce(0.0) { |a, v| a + v }) / vals size
        }
        self
    }
    transform(x) { x map { |r| (0..(r size - 1)) map { |j| (r at(j)) ?? (means at(j)) } } }
}

// cross-validation options: the same 5 stratified folds for every model
// (seeded, so they repeat), scored by the metric(s) given
cv_opts = { |metric| #{k: 5, seed: 7, metric: metric} }

// a score to 3 places
r3 = { |v| Math round(v * 1000) / 1000.0 }
```

## Choosing k

k-NN's choices are made with a grid search: each combination of *k* and weighting is cross-validated on the same folds, and the one with the highest ROC AUC wins. Scaling matters for k-NN, which adds up the differences in every feature, so standardizing is part of its pipeline.

```{clay #fig-knn caption="Cross-validated ROC AUC of k-NN by number of neighbours (mean and standard deviation over the 5 folds)."}
knn_search = Learn gridSearch({ |p|
    Learn pipeline([MeanImputer clone, Learn standardScaler, Learn knnClassifier(p)])
}, #{k: [11, 21, 31, 51, 71], weights: ["uniform", "distance"]}, x_all, y_all, cv_opts("rocAuc"))
best_knn = knn_search get("best")

Plot figure(#{figsize: [6, 3.5]})
["uniform", "distance"] each { |w|
    runs = (knn_search get("results")) filter { |r| ((r get("params")) get("weights")) == w }
    Plot errorbar(runs map { |r| (r get("params")) get("k") }, runs map { |r| r get("mean") },
                  #{yerr: runs map { |r| r get("std") }, fmt: "o-", capsize: 3, label: w})
}
Plot xlabel("k (neighbours)")
Plot ylabel("ROC AUC")
Plot legend(#{loc: "lower right"})
Plot title("Choosing k")
```

## Choosing C

Logistic regression has one setting, *C*, which controls how strongly its weights are held back: a smaller *C* keeps them closer to zero, giving a simpler model that a few unusual patients sway less. It is chosen the same way, by a grid search on the same folds:

```clay
lr_search = Learn gridSearch({ |p|
    Learn pipeline([MeanImputer clone, Learn standardScaler, Learn logisticRegression(p)])
}, #{C: [0.001, 0.01, 0.1, 1, 10, 100]}, x_all, y_all, cv_opts("rocAuc"))
best_lr = lr_search get("best")
lr_means = (lr_search get("results")) map { |r| r get("mean") }
```

The grid search picked *C* = `{clay} best_lr get("C")`, but on this dataset the choice hardly matters: from *C* = 0.01 up, every setting scores between `{clay} r3((lr_means slice(1, lr_means size)) min)` and `{clay} r3((lr_means slice(1, lr_means size)) max)`, far less than the spread across folds. Only the strongest penalty tried, *C* = 0.001, holds the weights back enough to cost a little (`{clay} r3(lr_means at(0))`).

## How they compare

With *C* = `{clay} best_lr get("C")` for logistic regression, and *k* = `{clay} best_knn get("k")` and `{clay} best_knn get("weights")` weights for k-NN, the four models are cross-validated on the same folds and scored by accuracy, F1 (the balance of precision and recall on the diabetic class) and ROC AUC:

```clay
// the network from above, built afresh for each fold
cv_network = {
    n = Ann network(#{"loss": "cross_entropy", "epochs": net bestEpoch, "quiet": true})
    n input(feature_count)
    n dense(feature_count * 2, "relu")
    n dense(feature_count, "relu")
    n output(1, "sigmoid")
    n
}

model_names = ["Baseline", "Logistic regression", "k-NN", "Network"]
model_builds = [
    { Learn pipeline([MeanImputer clone, Learn baseline]) },
    { Learn pipeline([MeanImputer clone, Learn standardScaler, Learn logisticRegression(best_lr)]) },
    { Learn pipeline([MeanImputer clone, Learn standardScaler, Learn knnClassifier(best_knn)]) },
    { Learn pipeline([MeanImputer clone, Learn standardScaler, Learn annClassifier(cv_network, #{seed: 42})]) }
]
cv_results = model_builds map { |build|
    Learn crossValidate(build, x_all, y_all, cv_opts(["accuracy", "f1", "rocAuc"]))
}

// mean (and standard deviation) over the folds, to 3 places
cv_mean = { |i, m| r3((cv_results at(i) get(m)) get("mean")) }
cv_std = { |i, m| r3((cv_results at(i) get(m)) get("std")) }

comparison = DataFrame fromColumns(#{
    model: model_names,
    accuracy: (0..3) map { |i| cv_mean(i, "accuracy") },
    f1: (0..3) map { |i| cv_mean(i, "f1") },
    rocAuc: (0..3) map { |i| cv_mean(i, "rocAuc") },
    aucStd: (0..3) map { |i| cv_std(i, "rocAuc") }
})
comparison println
```

All three models clearly beat the baseline, and they score close together. Logistic regression comes out a little ahead, with an accuracy of `{clay} cv_mean(1, "accuracy")` and a ROC AUC of `{clay} cv_mean(1, "rocAuc")`, against `{clay} cv_mean(2, "accuracy")` and `{clay} cv_mean(2, "rocAuc")` for k-NN and `{clay} cv_mean(3, "accuracy")` and `{clay} cv_mean(3, "rocAuc")` for the network. Those differences are well inside the spread across the folds (AUC standard deviations of `{clay} cv_std(1, "rocAuc")`, `{clay} cv_std(2, "rocAuc")` and `{clay} cv_std(3, "rocAuc")`), so none of the three has a measurable edge over the others. The F1 scores tell a similar story: the network's (`{clay} cv_mean(3, "f1")`) and logistic regression's (`{clay} cv_mean(1, "f1")`) are a little above k-NN's (`{clay} cv_mean(2, "f1")`), so at the 0.5 threshold they catch a few more of the diabetic patients. Like the confusion matrix, F1 depends on that threshold.

@fig-knn shows how the k-NN choice was made. The score improves from 11 neighbours to 21, then levels off: from 21 on, every setting scores within about 0.003 of the best, far less than the spread across folds, and weighting nearer patients more makes little difference. The grid search picked `{clay} best_knn get("k")`, but any *k* from 21 up would have done as well.

The cross-validated scores are also lower than the single test split suggested, where the network's ROC AUC was `{clay} r3(Learn rocAuc(test_labels, test_scores))`. That split happened to be on the easy side, which is the variability a 77-patient test set brings. Testing on every patient, as 5-fold cross-validation does, gives the more reliable estimate.

This is a common outcome on small tabular datasets: with 768 patients and 8 measurements, there is little structure for a network to find that a simpler model misses, and the simplest model with weights to train, logistic regression, does as well as any. The network remains the better choice where its other strengths matter, such as running in a few hundred bytes after quantization, as the previous section showed.

## What logistic regression learned

Logistic regression's weights say directly how each measurement moves its prediction. @fig-weights shows them for the model fitted on all 768 patients. Since the columns are standardized, the weights are on the same footing: each is the change in the log-odds of diabetes for one standard deviation more of that measurement, with the others held fixed.

```{clay #fig-weights caption="Logistic regression's weights, fitted on all 768 patients with the columns standardized: the change in the log-odds of diabetes for one standard deviation more of each measurement."}
lr_all = Learn pipeline([MeanImputer clone, Learn standardScaler, Learn logisticRegression(best_lr)]) fit(x_all, y_all)
lr_weights = lr_all model coef

Plot figure(#{figsize: [6, 4]})
Plot barh(features, lr_weights, #{color: "steelblue"})
Plot axvline(0, #{color: "gray", linewidth: 0.8})
Plot xlabel("Weight (log-odds per standard deviation)")
Plot title("Logistic regression weights")
```

Glucose has by far the largest weight (`{clay} r3(lr_weights at(1))`): a patient whose glucose is one standard deviation above average has about `{clay} Math round(Math exp(lr_weights at(1)) * 10) / 10.0` times the odds of diabetes of an otherwise identical patient. BMI comes next (`{clay} r3(lr_weights at(5))`), then pregnancies (`{clay} r3(lr_weights at(0))`) and the diabetes pedigree (`{clay} r3(lr_weights at(6))`), with age adding a little (`{clay} r3(lr_weights at(7))`). Blood pressure, skin thickness and insulin have weights close to zero: once glucose and BMI are known they add little, and skin thickness and insulin were missing for so many patients that their filled-in means carry little information.

This agrees with what the network relied on in @fig-importance, where only glucose clearly stood out, and with the correlation heatmap. It is the other strength of the simpler model: its reasoning can be read off a single chart, where the network's has to be probed from outside.
