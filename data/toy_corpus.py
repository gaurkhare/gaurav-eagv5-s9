"""
Toy bilingual (English + Telugu) corpus for the Session 9 loss-harness demo.

Design choices, stated up front (S9 is about not hiding the few lines between
model output and scalar loss -- the same honesty applies to the data):

- Every document is short, hand-written, and NOT sourced from copyrighted text.
- Telugu sentences are kept deliberately simple (greetings, numbers, basic
  facts) so they can be verified correct rather than risking subtly wrong
  agglutinative morphology in more complex sentences.
- No internet access is required to build the vocabulary or train -- this
  keeps the whole notebook one-command reproducible, matching the project's
  standing constraint.
- Documents are intentionally uneven in length, which is exactly what forces
  padding to matter (Part 1, item 3) and what makes document packing (item 4)
  a real demonstration rather than a contrived one.
"""

DOCUMENTS = [
    # -- English, short --
    "the capital of india is new delhi",
    "water boils at one hundred degrees celsius",
    "a triangle has three sides",
    "the sun rises in the east",
    # -- English, medium --
    "the transformer reads the whole sequence before it predicts the next token",
    "attention lets every position look at every earlier position in one step",
    "the output head turns a hidden state into one score per vocabulary word",
    "cross entropy measures how much probability the model gave the right answer",
    # -- English, longer --
    "gradient descent takes small steps downhill on the loss surface and each step "
    "uses the gradient computed from the current batch of training examples",
    "padding tokens exist only to make sequences the same length inside a batch "
    "and must never be allowed to contribute to the training loss",
    # -- Telugu, short and verifiably simple --
    "నమస్తే",
    "ఇది ఒక పరీక్ష వాక్యం",
    "నా పేరు గౌరవ్",
    "ఒకటి రెండు మూడు నాలుగు ఐదు",
    "సూర్యుడు తూర్పున ఉదయిస్తాడు",
    # -- Telugu, medium --
    "భారతదేశ రాజధాని ఢిల్లీ",
    "నీరు నూరు డిగ్రీల వద్ద మరుగుతుంది",
    "ఈ వాక్యం తెలుగు భాషలో ఉంది",
    # -- mixed / code-like, for variety --
    "def forward(tokens): return model(tokens)",
    "loss equals cross entropy of logits and targets",
]

# A held-out pair used specifically for the document-packing / boundary-mask
# demonstration (Part 1, item 4). Chosen to be unrelated in content, so an
# unmasked boundary visibly teaches a wrong association.
PACK_DOC_A = "the sun rises in the east"
PACK_DOC_B = "నా పేరు గౌరవ్"
