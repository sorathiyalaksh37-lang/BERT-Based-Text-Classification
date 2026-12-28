import { StatusBadge } from '../components/StatusBadge';

export function AboutModelPage() {
  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-semibold tracking-tight text-slate-100">
          About the BERT Sentiment Model
        </h2>
        <p className="mt-1 text-sm text-slate-400">
          Architecture, dataset, training setup, calibration, and inference pipeline details.
        </p>
      </div>

      <div className="grid gap-6 md:grid-cols-2">
        <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 space-y-2 text-sm text-slate-300">
          <div className="flex items-center justify-between">
            <h3 className="text-base font-semibold text-slate-100">Model Architecture</h3>
            <StatusBadge tone="indigo">bert-base-uncased</StatusBadge>
          </div>
          <ul className="list-disc space-y-1.5 pl-5 text-slate-300">
            <li>Architecture: <code className="text-slate-100">BertForSequenceClassification</code> (12 layers, 768 hidden size, 12 attention heads).</li>
            <li>Task: Binary sentiment classification (<code className="text-slate-100">0 = NEGATIVE</code>, <code className="text-slate-100">1 = POSITIVE</code>).</li>
            <li>Tokenizer: WordPiece (<code className="text-slate-100">vocab_size = 30,522</code>, <code className="text-slate-100">max_length = 256</code>).</li>
          </ul>
        </section>

        <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 space-y-2 text-sm text-slate-300">
          <div className="flex items-center justify-between">
            <h3 className="text-base font-semibold text-slate-100">IMDb Dataset & Training</h3>
            <StatusBadge tone="slate">Validation-Only Metrics</StatusBadge>
          </div>
          <ul className="list-disc space-y-1.5 pl-5 text-slate-300">
            <li>Source: Official Stanford IMDb Large Movie Review Dataset (cleaned &amp; leakage-safe split).</li>
            <li>Split: 19,823 training reviews / 4,956 stratified validation reviews (official test set kept untouched).</li>
            <li>Training: 3 epochs, AdamW (<code className="text-slate-100">lr = 2e-5</code>), effective batch size 16, float32, best checkpoint selected at Epoch 3 (<code className="text-slate-100">val_f1 = 0.9154</code>).</li>
          </ul>
        </section>

        <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 space-y-2 text-sm text-slate-300 md:col-span-2">
          <h3 className="text-base font-semibold text-slate-100">End-to-End Inference Pipeline</h3>
          <p>
            Incoming text undergoes conservative preprocessing (<code className="text-slate-100">clean_text()</code> removes HTML tags/entities and normalizes whitespace while preserving contractions and negations), WordPiece tokenization (<code className="text-slate-100">max_length = 256</code>), cached BERT forward pass under <code className="text-slate-100">torch.inference_mode()</code>, temperature scaling (<code className="text-slate-100">logits / 2.193095</code>), softmax, and threshold classification (<code className="text-slate-100">positive_probability &gt;= 0.43</code>).
          </p>
        </section>
      </div>
    </div>
  );
}
