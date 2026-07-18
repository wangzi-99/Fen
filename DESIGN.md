# Design

## System
The interface is a restrained product UI for a spectrometer teaching and demonstration platform. It should read as a precision lab instrument rather than a generic dashboard or flashy competition poster.

## Visual Direction
- Register: product UI with competition-level polish.
- Scene: classroom demonstration and laboratory operation, often on a laptop or projected display, sometimes in weak lab lighting.
- Mood: precise, composed, instructional, quietly technical.

## Color
Use a dark calibrated shell with light working surfaces where users read, type, and inspect images. The palette should feel like a precision instrument bench: cool technical neutrals, measured teal for primary action/state, amber for measurement emphasis, and restrained blue for report/control structure.

- Ink: `#0e1a2b`
- Muted ink: `#526173`
- Page background: `#e7edf1`
- Panel surface: `#f4f7f8`
- Elevated surface: `#ffffff`
- Instrument rail: `#08141f`
- Primary accent: `#0f6d7c`
- Primary accent strong: `#095b68`
- Secondary accent: `#b97416`
- Lab blue: `#244a73`
- Success: `#0c7b57`
- Warning: `#b66f0f`
- Danger: `#b93a36`
- Border: `#cbd7e0`

Accents are for current selection, primary actions, instrument state, and measured highlights. Avoid broad purple-blue gradients, decorative glow, and saturated inactive states.

## Typography
Use a single product UI stack:

`"Microsoft YaHei UI", "Microsoft YaHei", "Segoe UI", system-ui, sans-serif`

Keep headings compact. Product screens should use clear hierarchy through weight, spacing, and panel structure rather than oversized display type.

## Layout
- Top navigation should feel like an instrument rail.
- Primary work areas should be structured by task: assistant, camera inspection, recognition, motor control, report scoring.
- Camera and data panels need stable dimensions and high contrast.
- Use 8-12px radius for most panels and controls.
- Avoid nested card effects and heavy shadows.

## Components
- Buttons share the same radius, focus ring, and hover behavior.
- Dangerous controls use solid red only when the action is destructive or urgent.
- Inputs and selects use light backgrounds, clear borders, and visible focus states.
- Empty states explain the next action in one short line.
- Modals and drawers use the same rail/header treatment as the main app.

## Motion
Motion is limited to state feedback, hover affordance, page arrival, and drawer/modal transitions. Drawers and modals fade while translating, so the interface feels responsive without feeling theatrical. Keep transitions around 180-260ms. Respect `prefers-reduced-motion`.

## Notes
The project currently uses Flask templates with inline styles and native JavaScript. Preserve that framework. The shared stylesheet `static/instrument-ui.css` provides the visual system without changing routes or frontend architecture.
