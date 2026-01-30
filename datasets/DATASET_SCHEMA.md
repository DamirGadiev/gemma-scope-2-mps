# Fine-tuning Dataset Schema for Physics Understanding

## Purpose
Train an instruction-tuned (IT) Gemma model to better understand and reason about physics concepts.
The goal is NOT accuracy optimization, but to create clear physics reasoning that we can analyze with SAEs.

## File Location
- **Fine-tuning:** `datasets/fine-tuning/physics_reasoning_train.csv`
- **Evaluation:** `datasets/evaluation/physics_reasoning_eval.csv`

## CSV Schema

| Column | Type | Required | Description |
|--------|------|----------|-------------|
| `id` | int | Yes | Unique identifier |
| `concept` | string | Yes | Physics concept (e.g., "newton_motion", "conservation_energy") |
| `subconcept` | string | No | More specific topic (e.g., "free_fall", "kinetic_to_potential") |
| `difficulty` | string | Yes | One of: "easy", "medium", "hard" |
| `prompt` | string | Yes | The user's question or scenario |
| `response` | string | Yes | The ideal physics explanation/answer |

## Example Rows

```csv
id,concept,subconcept,difficulty,prompt,response
1,newton_motion,free_fall,easy,"Why do objects fall toward Earth?","Objects fall toward Earth due to gravitational attraction. According to Newton's law of universal gravitation, any two masses attract each other. Earth's large mass creates a gravitational field that pulls objects toward its center, causing them to accelerate at approximately 9.8 m/s²."
2,conservation_energy,kinetic_potential,medium,"A ball is thrown straight up. Describe the energy transformations.","When thrown upward, the ball starts with kinetic energy (KE = ½mv²). As it rises, kinetic energy converts to gravitational potential energy (PE = mgh). At the peak, KE is zero and PE is maximum. During descent, PE converts back to KE. Total mechanical energy remains constant (ignoring air resistance)."
3,electromagnetism,electric_field,medium,"What happens to a positive charge placed in a uniform electric field?","A positive charge in a uniform electric field experiences a constant force F = qE in the direction of the field. This causes constant acceleration a = qE/m. The charge moves along a straight path (if initially at rest) or a parabolic path (if it has initial velocity perpendicular to the field), similar to projectile motion in gravity."
```

## Physics Concepts to Cover

### Mechanics (30-40%)
- `newton_motion` - Newton's laws, forces, acceleration
- `newton_gravity` - Gravitational force, weight, orbits
- `kinematics` - Position, velocity, acceleration relationships
- `momentum` - Conservation of momentum, collisions
- `rotational` - Torque, angular momentum, rotation

### Energy (20-25%)
- `conservation_energy` - Energy conservation, transformations
- `work_power` - Work-energy theorem, power
- `potential_energy` - Gravitational, elastic, electric PE

### Electromagnetism (20-25%)
- `electric_field` - Coulomb's law, electric fields
- `magnetic_field` - Magnetic forces, Lorentz force
- `circuits` - Ohm's law, circuit analysis
- `em_waves` - Light, electromagnetic spectrum

### Thermodynamics (10-15%)
- `thermo_laws` - Laws of thermodynamics
- `heat_transfer` - Conduction, convection, radiation
- `ideal_gas` - Gas laws, kinetic theory

### Modern Physics (5-10%)
- `relativity` - Special relativity basics
- `quantum` - Wave-particle duality, uncertainty

## Dataset Requirements

### Fine-tuning Set
- **Size:** 500-1000 examples
- **Balance:** Roughly equal across concept categories
- **Difficulty mix:** 40% easy, 40% medium, 20% hard
- **Response length:** 50-200 words (clear, educational)

### Evaluation Set
- **Size:** 100-200 examples
- **No overlap** with fine-tuning set
- **Same concept distribution** as fine-tuning

## Response Guidelines

Good responses should:
1. **State the relevant physics principle** (e.g., "According to Newton's second law...")
2. **Apply it to the specific scenario**
3. **Include relevant equations** where appropriate (use plain text: F=ma, E=mc^2)
4. **Explain the reasoning**, not just the answer
5. **Be educational** - as if teaching a student

Avoid:
- Overly long responses (>200 words)
- Responses without physics reasoning
- Vague or hand-wavy explanations
- Incorrect physics

---

# Coding Agent Prompt

Use this prompt to generate the dataset with an AI coding agent:

```
Create a CSV file for fine-tuning a language model on physics reasoning.

Requirements:
- Generate 600 unique physics question-answer pairs
- Follow this exact CSV schema: id,concept,subconcept,difficulty,prompt,response
- Cover these physics domains with roughly equal distribution:
  * Mechanics (newton_motion, newton_gravity, kinematics, momentum, rotational)
  * Energy (conservation_energy, work_power, potential_energy)
  * Electromagnetism (electric_field, magnetic_field, circuits, em_waves)
  * Thermodynamics (thermo_laws, heat_transfer, ideal_gas)
  * Modern Physics (relativity, quantum) - smaller portion

- Difficulty distribution: 40% easy, 40% medium, 20% hard
- Each prompt should be a clear physics question or scenario
- Each response should:
  1. Name the relevant physics principle
  2. Apply it to the scenario
  3. Include equations where helpful (plain text like F=ma)
  4. Be 50-150 words, educational in tone

- Ensure physical correctness - all physics must be accurate
- Vary question styles: "Why does...", "What happens when...", "Explain...", "Calculate..." (conceptual, not numerical)
- No duplicate concepts or scenarios

Output as a valid CSV file with proper escaping for quotes and commas.
```
