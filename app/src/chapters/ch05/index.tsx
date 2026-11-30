import type { Chapter } from '../types';

// Chapter 5 is the template for every other chapter: one file per section, each
// loaded on demand and exporting its component and its questions.
export const chapter: Chapter = {
  id: 'ch05',
  num: '5',
  title: 'Memory architecture and data locality',
  pages: '93–121',
  sections: [
    {
      id: 'start', num: '', title: 'Before you start', pages: '93',
      lede: 'What this chapter is for, the kernel it takes apart, and a check on what it assumes you remember.',
      load: () => import('./S50').then((m) => ({ Component: m.S50, questions: m.questions50 })),
      vietnamese: () => import('./S50?pmpp-language=vi').then((m) => ({ Component: m.S50, questions: m.questions50 })),
    },
    {
      id: '5.1', num: '5.1', title: 'Memory bandwidth as a performance limiter', pages: '93–97',
      lede: 'Tell whether a kernel is held back by arithmetic or by memory, and by how much.',
      load: () => import('./S51').then((m) => ({ Component: m.S51, questions: m.questions51 })),
      vietnamese: () => import('./S51?pmpp-language=vi').then((m) => ({ Component: m.S51, questions: m.questions51 })),
    },
    {
      id: '5.2', num: '5.2', title: 'Where data can live', pages: '98–104',
      lede: 'Say which memory each variable of a kernel lands in, who can see it, and how many copies exist.',
      load: () => import('./S52').then((m) => ({ Component: m.S52, questions: m.questionsS52 })),
      vietnamese: () => import('./S52?pmpp-language=vi').then((m) => ({ Component: m.S52, questions: m.questionsS52 })),
    },
    {
      id: '5.3', num: '5.3', title: 'Tiling for reduced memory traffic', pages: '104–107',
      lede: 'See the redundant fetches in the naive kernel and how sharing them inside a block removes them.',
      load: () => import('./S53').then((m) => ({ Component: m.S53, questions: m.questionsS53 })),
      vietnamese: () => import('./S53?pmpp-language=vi').then((m) => ({ Component: m.S53, questions: m.questionsS53 })),
    },
    {
      id: '5.4', num: '5.4', title: 'A tiled matrix multiplication kernel', pages: '108–112',
      lede: 'Write the tiled kernel, place its two barriers, and say what each one protects.',
      load: () => import('./S54').then((m) => ({ Component: m.S54, questions: m.questionsS54 })),
      vietnamese: () => import('./S54?pmpp-language=vi').then((m) => ({ Component: m.S54, questions: m.questionsS54 })),
    },
    {
      id: '5.5', num: '5.5', title: 'Boundary checks', pages: '112–115',
      lede: 'Make the kernel correct for any size and for rectangular matrices.',
      load: () => import('./S55').then((m) => ({ Component: m.S55, questions: m.questionsS55 })),
      vietnamese: () => import('./S55?pmpp-language=vi').then((m) => ({ Component: m.S55, questions: m.questionsS55 })),
    },
    {
      id: '5.6', num: '5.6', title: 'Memory use and occupancy', pages: '115–118',
      lede: 'Budget shared memory against the number of threads a device can keep resident.',
      load: () => import('./S56').then((m) => ({ Component: m.S56, questions: m.questionsS56 })),
      vietnamese: () => import('./S56?pmpp-language=vi').then((m) => ({ Component: m.S56, questions: m.questionsS56 })),
    },
    {
      id: 'labs', num: '', title: 'Labs', pages: null,
      lede: 'Five labs on your own GPUs: measure, tile, generalise, debug, and size shared memory at run time.',
      load: () => import('./Labs').then((m) => ({ Component: m.Labs, questions: m.questionsLabs })),
      vietnamese: () => import('./Labs?pmpp-language=vi').then((m) => ({ Component: m.Labs, questions: m.questionsLabs })),
    },
    {
      id: 'wrap', num: '5.7', title: 'Summary and exercises', pages: '118–121',
      lede: 'What to carry forward, and a mixed check on the whole chapter.',
      load: () => import('./Wrap').then((m) => ({ Component: m.Wrap, questions: m.questionsWrap })),
      vietnamese: () => import('./Wrap?pmpp-language=vi').then((m) => ({ Component: m.Wrap, questions: m.questionsWrap })),
    },
  ],
};
