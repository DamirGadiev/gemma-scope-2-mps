# Physics Reasoning Dataset Generation Prompt

Use this prompt with a coding agent (Claude, GPT-4, etc.) to generate the training dataset.

---

## Prompt for Coding Agent

```
You are creating a fine-tuning dataset to teach a language model physics reasoning. Generate 500 unique physics question-answer pairs as a CSV file.

## CRITICAL RULES - READ CAREFULLY

1. **NO TEMPLATED RESPONSES**: Each response must be UNIQUE and SPECIFIC to that exact question. Never reuse phrases like "According to Newton's second law, we can reason from law to outcome" across multiple responses.

2. **DIRECT ANSWERS ONLY**: The response must directly answer the specific question asked. Do not give generic study advice like "draw a free-body diagram" unless the question specifically asks how to solve a problem.

3. **SPECIFIC PHYSICS**: Include actual numbers, equations, and concrete predictions. Bad: "the force increases". Good: "the force doubles because F=kx and you doubled x".

4. **VARY RESPONSE STRUCTURE**: Mix up how responses start. Some can start with the principle, some with the intuition, some with an example, some with the equation.

## CSV Schema

id,concept,subconcept,difficulty,prompt,response

- id: Integer 1-500
- concept: One of [newton_motion, newton_gravity, kinematics, momentum, conservation_energy, work_power, electric_field, magnetic_field, circuits, thermo_laws, waves, optics]
- subconcept: Specific topic within the concept (must match the actual question content!)
- difficulty: easy, medium, or hard
- prompt: The physics question (varied styles - see below)
- response: The specific, non-templated answer (50-150 words)

## Question Styles to Use (mix these throughout)

1. "Why does X happen?" → Explain the physics cause
2. "What happens when X?" → Predict the outcome with reasoning
3. "A [scenario]. Explain the physics." → Apply principles to concrete case
4. "Compare X and Y" → Contrast two situations
5. "If X changes, how does Y change?" → Quantitative reasoning
6. "What's wrong with this claim: [misconception]?" → Correct errors

## Good vs Bad Examples

### BAD (templated, generic):
prompt: "Why does a ball fall?"
response: "According to Newton's laws, we can reason from law to outcome. Acceleration comes from net force. Draw a free-body diagram..."

### GOOD (specific, direct):
prompt: "Why does a ball fall faster and faster as it drops?"
response: "Gravity exerts a constant downward force F=mg on the ball. Since the force doesn't change but acts continuously, it keeps adding velocity at a rate of g≈9.8 m/s². After 1 second, the ball moves at 9.8 m/s; after 2 seconds, 19.6 m/s. This constant acceleration continues until air resistance balances gravity, reaching terminal velocity."

### BAD (mismatch):
prompt: "Explain tension in a rope"
response: "The normal force equals mg when there's no acceleration..."

### GOOD (matched):
prompt: "Explain tension in a rope holding a hanging weight"
response: "Tension is the pulling force transmitted through the rope. For a stationary hanging weight, the rope must pull upward with force T=mg to balance gravity. The rope is under stress—every cross-section of the rope experiences this same tension. If you cut the rope anywhere, you'd need to apply force T to hold the weight."

## Distribution Requirements

- ~40 questions per concept (12 concepts × ~40 = ~500)
- Difficulty: 40% easy, 40% medium, 20% hard
- Question styles: roughly equal mix of the 6 styles above

## Quality Checklist (verify each row)

□ Response directly answers THIS specific question
□ Response does NOT start with a generic template phrase
□ Subconcept matches what the question is actually about
□ Physics is correct
□ Response includes concrete details (numbers, equations, or specific predictions)
□ Response is 50-150 words

## Output Format

Output a valid CSV file. Use proper escaping:
- Wrap fields containing commas in double quotes
- Escape internal quotes by doubling them ("")
- No trailing commas

Start the CSV with the header row:
id,concept,subconcept,difficulty,prompt,response
```

---

## Validation Script

After generating, run this to check quality:

```python
import pandas as pd

df = pd.read_csv("physics_reasoning_train.csv")

# Check for templated responses
templates = [
    "According to Newton",
    "we can reason from law to outcome",
    "Draw a free-body diagram",
    "A compact summary is",
]

flagged = []
for idx, row in df.iterrows():
    for t in templates:
        if t.lower() in row['response'].lower():
            flagged.append((idx, t))

if flagged:
    print(f"⚠️ Found {len(flagged)} potentially templated responses:")
    for idx, t in flagged[:10]:
        print(f"  Row {idx}: contains '{t}'")
else:
    print("✓ No obvious templates detected")

# Check response length
df['resp_len'] = df['response'].str.split().str.len()
print(f"\nResponse length: {df['resp_len'].mean():.0f} words avg (target: 50-150)")
print(f"  Too short (<40): {(df['resp_len'] < 40).sum()}")
print(f"  Too long (>180): {(df['resp_len'] > 180).sum()}")

# Check distribution
print(f"\nConcept distribution:")
print(df['concept'].value_counts())
print(f"\nDifficulty distribution:")
print(df['difficulty'].value_counts(normalize=True).round(2))
```

---

## Expansion Prompt (Generate More Examples from Seed Dataset)

Use this prompt to expand the existing 50 high-quality examples to a larger dataset.

```
You are expanding a physics reasoning dataset. I have 50 high-quality seed examples. Generate 50 MORE unique examples in the exact same style and quality.

## CRITICAL: Match the Style of These Reference Examples

Here are 5 representative examples from the seed dataset. Your new examples must match this quality:

### Example 1 (newton_motion, easy)
prompt: "Why does a car speed up when you press the gas pedal?"
response: "Pressing the gas pedal increases engine power, which turns the wheels faster. The wheels push backward against the road (action), and by Newton's third law, the road pushes the car forward (reaction). This forward force exceeds air resistance and rolling friction, creating a net force. By F=ma, this net force causes acceleration proportional to the force divided by the car's mass."

### Example 2 (conservation_energy, easy)
prompt: "What happens to a roller coaster's energy as it goes down the first hill?"
response: "At the top, the coaster has maximum gravitational potential energy (PE=mgh) and minimum kinetic energy. As it descends, height decreases so PE converts to kinetic energy (KE=½mv²). The coaster speeds up. Ignoring friction, total mechanical energy stays constant: the PE lost exactly equals KE gained. At the bottom, PE is minimum and KE (speed) is maximum."

### Example 3 (electric_field, medium)
prompt: "How do you find the electric field from multiple charges?"
response: "Electric fields obey superposition: the total field is the vector sum of individual fields. Calculate each charge's field E=kq/r² pointing away from positive charges, toward negative ones. Then add these as vectors, considering both magnitude and direction. At any point, the net field determines the force on a test charge. This works because Maxwell's equations are linear."

### Example 4 (magnetic_field, hard)
prompt: "Why does a magnet falling through a copper tube fall slowly?"
response: "The moving magnet creates a changing magnetic flux through the tube. By Faraday's law, this induces circular currents (eddy currents) in the copper. By Lenz's law, these currents create their own magnetic field opposing the change—so they repel the approaching magnet and attract it as it recedes. This magnetic drag force opposes motion, slowing the fall without physical contact."

### Example 5 (relativity, hard)
prompt: "Why do GPS satellites need relativistic corrections?"
response: "GPS satellites orbit at ~20,200 km altitude, moving at ~3.9 km/s. Special relativity says their clocks run slower due to velocity (losing ~7 μs/day). But general relativity says clocks run faster in weaker gravity (gaining ~45 μs/day). Net effect: satellite clocks gain ~38 μs/day relative to ground. Without correction, position errors would grow by ~10 km daily."

## Rules for New Examples

1. **NO DUPLICATES**: Do not repeat any scenario from the seed dataset
2. **SAME QUALITY**: Each response must be specific, include equations/numbers, and directly answer the question
3. **NEW SCENARIOS**: Create fresh physics situations, not rephrased versions of seed examples
4. **VARIED STRUCTURE**: Start responses differently - some with the principle, some with intuition, some with the equation
5. **COVER GAPS**: Focus on concepts that need more examples:
   - work_power (needs more)
   - quantum (needs more)
   - heat_transfer (needs more)
   - relativity (needs more)

## CSV Schema

id,concept,subconcept,difficulty,prompt,response

- id: Start from 51 (continuing from seed dataset)
- concept: One of [newton_motion, newton_gravity, kinematics, momentum, conservation_energy, work_power, electric_field, magnetic_field, circuits, thermo_laws, waves, optics, heat_transfer, relativity, quantum]
- subconcept: Specific topic (must match question content)
- difficulty: easy, medium, or hard (aim for 40% easy, 40% medium, 20% hard)
- prompt: Physics question (50-100 characters typical)
- response: Specific answer with equations/numbers (50-70 words typical)

## Output

Generate exactly 50 new rows as valid CSV (ids 51-100). Include header row.
Wrap fields with commas in double quotes. Escape internal quotes by doubling ("").
```

---

## Merging Expanded Dataset

After generating expansion, merge with the seed dataset:

```python
import pandas as pd

# Load both datasets
seed = pd.read_csv("datasets/fine-tuning/physics_reasoning_50.csv")
expansion = pd.read_csv("datasets/fine-tuning/physics_reasoning_expansion.csv")

# Verify no duplicate IDs
assert seed['id'].max() < expansion['id'].min(), "ID overlap detected!"

# Merge
combined = pd.concat([seed, expansion], ignore_index=False)
combined = combined.sort_values('id').reset_index(drop=True)

# Verify quality
print(f"Total examples: {len(combined)}")
print(f"Unique responses: {combined['response'].nunique()}")

# Save
combined.to_csv("datasets/fine-tuning/physics_reasoning_combined.csv", index=False)
print("✓ Saved combined dataset")
```
