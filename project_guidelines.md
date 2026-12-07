Research Project Guidelines
Natural Language Processing and Large Language Models
MDC_53607_EP

Work in a group of 2–3 students to investigate a clearly defined research question related to machine learning, ideally natural language processing, using large language models (LLMs). The project accounts for 50% of the final course grade.

The central learning objective is to develop the ability to verify AI-generated outputs. Your evaluation will consider both the quality of your research and how critically you interact with AI: how you check its suggestions, identify errors, correct them, and establish which conclusions are supported by evidence.

1 Project scope and research question
Choose a focused question that can be investigated within the time and resources available. State a testable hypothesis and explain what evidence would support or challenge it. LLMs should play a meaningful role in the research process, for example by assisting with literature exploration, experimental design, implementation, analysis, or as the models being studied.

A successful project goes beyond building a demonstration or describing a tool. It makes a justified claim based on a systematic investigation. A small, carefully controlled study is preferable to a broad question that cannot be evaluated convincingly.

Possible questions include:

Does adding retrieved context improve factual accuracy on a defined question-answering task, and which errors remain?
Does a particular prompting strategy improve classification performance compared with a simple baseline?
How reliable is an LLM as an evaluator of generated text when compared with human judgments on a small, clearly defined sample?
Can LLM-generated training examples improve a small NLP model, and how do errors in those examples affect the result?
These are illustrative directions. You may propose another relevant question. An original methodological contribution or a publishable result is not required; a rigorous investigation and a well-supported answer are the main goals.

2 Research process and verification
Define your question and hypothesis, select suitable data and methods, and establish a baseline or comparison where appropriate. Explain your evaluation metrics and keep enough information to make your experiments understandable and reproducible.

Throughout the project, treat AI outputs as proposals to be checked. Verification should use evidence beyond the model’s own assurances. Asking the same model to confirm its answer, or obtaining agreement from another model, is not sufficient on its own.

Literature and factual claims: locate and read the original sources. Check that cited papers exist and support the claims made.
Code and calculations: inspect the implementation, test meaningful cases, and independently check important calculations or outputs.
Experimental design: check for data leakage, unsuitable comparisons, misleading metrics, and conclusions that exceed the evidence.
Model outputs and annotations: examine representative examples and failure cases using reference answers, explicit criteria, or human review.
When you identify an error, explain how you discovered it, what you changed, and how you checked the correction. If you cannot resolve an issue, state the uncertainty and its effect on your conclusions.

Keep a concise record of consequential AI interactions during the project. The report should present selected examples that explain your decisions; a full chat transcript is not needed.

What to document	Illustrative example
AI suggestion or output	The AI generated an evaluation script that reported high accuracy.
Independent check and error found	Manual inspection showed that preprocessing had allowed test examples into the training data.
Correction	The group fixed the split and reran preprocessing using training data only.
Verification and consequence	The group checked that the splits were disjoint and reran the experiment. Lower accuracy required a more cautious conclusion.
Your grade does not depend on finding a particular number of AI errors. If an output passes your checks, describe the checks and their limits. Do not invent failures. Careful verification, transparent correction, and honest reporting are valued.

3 Written report
Submit a report of at most 4 pages, excluding references. Use a readable format. The four-page limit includes figures, tables, and the mandatory AI-use statement. Present the essential evidence in the report itself.

The report must cover:

Research question and motivation. Define the question, its relevance, and the context needed to understand it.
Hypothesis. State what you expected and how the hypothesis could be tested.
Methods and research process. Describe the data, models, experimental setup, comparisons, and evaluation. Explain how you used AI and which decisions your group made.
Verification and corrections. Present concrete checks of consequential AI outputs, any errors or weaknesses identified, and how you corrected and rechecked them.
Results and discussion. Report your findings, relate them to the hypothesis, and discuss failure cases, limitations, and remaining uncertainty.
AI-use statement (does not count towards the 4-page limit). Include the disclosure described below.
You may combine sections to make effective use of the page limit. Include all group members’ names and a brief description of their contributions. Cite sources for ideas, methods, datasets, and claims that rely on prior work.

4 Mandatory AI use statement
Identify the AI tools and models used, including the version or model identifier where available and the dates of use. Explain which tasks they supported and which outputs you incorporated, revised, or rejected. Summarize how you verified consequential outputs and identify any important limitations that remain.

A generic statement such as “we used AI” is insufficient. Your group remains responsible for all submitted content, including AI-assisted code, citations, analysis, and writing.

You may adapt this structure:

“We used [tool and model identifier, dates] for [specific tasks]. We incorporated or revised [outputs] and rejected [suggestions, if applicable]. We verified these outputs using [sources, tests, experiments, or manual checks]. The main errors or limitations were [details], which we addressed by [corrections and follow-up checks]. The remaining uncertainty is [details]. The group designed and carried out [its own contributions] and takes responsibility for the submitted work.”

5 Evaluation, submission and presentation
The final evaluation of the project is based on the quality of your report (include codes/implementation as supplementary) and the oral presentation.

By the end of the third lecture (24/11/2026), please submit your group situation to this spreadsheet.

Please also submit a draft of the question, hypothesis, and verification plan by the end of 15/12/2026.
Submit the final report through Moodle by the end of 03/01/2027. Late penalties will be applied for late submissions.

For presentations, each group will give a 7-minute presentation, followed by 3 minutes of questions and answers. The seven-minute limit is strict. Rehearse your talk and focus on the research question, hypothesis, method, key findings, and conclusions.

Include at least one important example of how you verified an AI output and what that check revealed. All group members should be prepared to explain the research, the use of AI, and the evidence supporting the conclusions during the question-and-answer session.

6 Assessment criteria and clarifications
The project will be assessed on the following dimensions:

Research question and hypothesis: clarity, relevance, and a manageable scope.
Research methodology: justified choices, suitable comparisons, sound evaluation, and reproducibility.
Critical use of AI: transparent documentation of meaningful interactions, independent verification, and justified correction of errors.
Results and interpretation: accurate reporting, conclusions supported by evidence, and thoughtful treatment of limitations.
Communication and understanding: a clear report, an informative presentation, and well-supported answers to questions.
Verification is a central assessment criterion. Strong task performance alone is insufficient when the underlying process or claims have not been checked. Conversely, a negative or inconclusive result can form a strong project when the investigation is rigorous and the conclusions are appropriately qualified.

You may use AI throughout the research and writing process, provided its use is disclosed and its consequential outputs are checked. You should be able to explain and defend the work you submit. The number of prompts, the length of your chat history, and the use of a larger or more expensive model are not measures of project quality.