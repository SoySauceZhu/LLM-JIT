# LLM-JIT English Talk Script

Start each slide around the time shown. Speak the paragraphs and use the headings as cues. Aim to finish around **9:30** at a measured pace. The talk ends on slide 15, with slides 16–20 available for questions.

## 01 · 0:00 — Just-in-time distillation

Hi everyone. My project asks when it makes sense to replace a large model with a small one for a recurring classification task. The idea is to let a Teacher handle requests first, then use its answers to train a Student. I’ll show how much that can save, and what happens to accuracy when we test on a later batch of requests.

## 02 · 0:35 — From historical requests to future traffic

We used mortgage complaints from the Consumer Financial Protection Bureau. DeepSeek labeled the January through September complaints, and those labels trained the Students. We used 1,013 October complaints to choose the models and confidence thresholds. Then we evaluated those fixed choices on 2,024 November and December complaints. The original complaint categories serve as the reference for accuracy.

## 03 · 1:10 — The Student models

We compare two deployment options. The first fine-tunes Gemma 3 using LoRA. The second keeps a small BGE text encoder fixed and trains a logistic regression classifier on its embeddings. I’ll call that option BGE plus LR. Qwen also appears in the learning curves as a quality comparison.

## 04 · 1:40 — Accuracy as training data grows

Here, moving to the right means training on more Teacher labels. Accuracy generally improves, with some dips along the way. Qwen reaches about 77 percent on Validation, closest to the Teacher’s 78.6 percent. This chart shows what the Students can do on their own.

## 05 · 2:05 — Quality beyond accuracy

Accuracy gives every complaint equal weight. Macro F1 gives every category equal weight, so it makes weak performance on smaller categories easier to see. Every pure Student fell short of our Validation target. That gave us a reason to try confidence gating before replacing the Teacher.

## 06 · 2:35 — Where the GPU price comes from

We convert measured GPU instance time into dollars using an hourly rental rate. Centron lists the same Quadro RTX 6000 we benchmarked. With CPU, memory, and storage added, the euro price converts to about 46 US cents per hour before tax. We round that up to 50 cents for the main scenario. Akamai lists the same configuration at a dollar fifty per hour, which gives us a higher price to test. Teacher costs come from the recorded API token counts.

## 07 · 3:25 — Fixed deployment cost

These plots show the cost we incur before a Student starts serving. At 9,000 labels, Gemma costs about 58 cents to prepare, train, and deploy. BGE plus LR costs about three tenths of a cent. The y-axes have different scales. The difference in fixed cost matters because each model has to earn that money back.

## 08 · 4:00 — Confidence gating

The rule is simple. If the Student’s confidence falls below the threshold, we use the Teacher’s answer. Raising the threshold sends more requests to the Teacher and increases cost. It usually helps accuracy here, although the Teacher can also replace a correct Student answer with a wrong one.

## 09 · 4:30 — How to read payback

Each line starts below zero because we pay the fixed cost up front. After the Student is ready, every request adds the difference between what we would have paid the Teacher and the hybrid’s modeled serving cost. The zero crossing is the payback point.

## 10 · 5:00 — Choosing the Validation candidates

On the October Validation set, BGE plus LR at a threshold of point six eight matched the Teacher’s observed accuracy at a much lower projected cost. The point six zero threshold cost less and accepted more Student answers. We carried both into Test, along with the Gemma option chosen for quality.

## 11 · 5:30 — Why the cost of errors matters

A cheaper classifier can still be a bad deal if its errors are expensive. We deduct the cost of any extra mistakes relative to the Teacher. Validation suggested that a higher threshold could be worth paying for. We then checked the same policies on requests from the following two months.

## 12 · 6:00 — What held up on Test

We kept the two model checkpoints and all three thresholds fixed. The open markers show Validation and the filled markers show Test. BGE plus LR, on its own, reached 76 percent accuracy, compared with about 68 percent for Gemma at the selected checkpoints. For all three gated policies, accuracy went up on Test while macro F1 went down. Looking at both metrics changes how we read the result.

## 13 · 6:45 — Cost and accuracy on Test

This is the main result. BGE plus LR at point six eight reached 78.75 percent accuracy. The Teacher reached 79.45 percent, a gap of about seven tenths of a percentage point. Using the Test workload to project 5,000 requests, the LR policy costs about 16 cents, versus about 79 cents for the Teacher. That’s a 79 percent reduction in modeled compute cost. Gemma came closer in accuracy, but sent about three out of four requests back to the Teacher and cost slightly more than the Teacher alone.

## 14 · 7:40 — Requests to break even

Once the Student is ready, the two LR settings recover their fixed costs after 23 and 25 requests. Gemma needs just over 6,000. At the higher quote of a dollar fifty per GPU hour, LR at point six eight still saves about 76 percent over 5,000 requests in the model. These estimates charge for occupied GPU time. A live service also has to account for paid idle time and billing increments.

## 15 · 8:30 — What I would take forward

If compute cost is the priority, I’d start with the point six zero threshold. If we assume each extra error costs one cent, point six eight has the higher estimated net benefit. It makes fewer mistakes at the cost of more Teacher calls. Before deploying, I’d measure the actual throughput on this category of requests and check which mistakes matter most to the business.

My takeaway is that a simple classifier can take most requests off the Teacher, with a small measured accuracy gap and substantial projected savings. Thank you.
