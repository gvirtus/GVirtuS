# Logos

The mark joins the two ideas of the project: a large disc with the **V** of virtualization, and a smaller one,
attached to it, with the **G** of the graphics processor that is somewhere else.

| File | Use |
| --- | --- |
| [`gvirtus-logo-light.svg`](gvirtus-logo-light.svg) | symbol and name, on light backgrounds |
| [`gvirtus-logo-dark.svg`](gvirtus-logo-dark.svg) | symbol and name, on dark backgrounds |
| [`gvirtus-logo-mono-black.svg`](gvirtus-logo-mono-black.svg), [`gvirtus-logo-mono-white.svg`](gvirtus-logo-mono-white.svg) | one colour, for print and engraving |
| [`gvirtus-symbol.svg`](gvirtus-symbol.svg) | the symbol alone, for avatars and slides |
| [`gvirtus-symbol-mono-black.svg`](gvirtus-symbol-mono-black.svg), [`gvirtus-symbol-mono-white.svg`](gvirtus-symbol-mono-white.svg) | the symbol in one colour |
| [`gvirtus-favicon.svg`](gvirtus-favicon.svg) | simplified, for 16 to 48 pixels |
| [`png/`](png) | the same in pixels, where SVG is not accepted |

| Colour | Value |
| --- | --- |
| Green | `#8CC152` |
| Ink | `#141813` |

Prefer the SVG files. In Markdown, let the page choose between light and dark:

```html
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/logos/gvirtus-logo-dark.svg">
  <img alt="GVirtuS" src="docs/logos/gvirtus-logo-light.svg" width="420">
</picture>
```
