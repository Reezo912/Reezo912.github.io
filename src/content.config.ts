import { defineCollection, z } from 'astro:content';
import { glob } from 'astro/loaders';

const posts = defineCollection({
  loader: glob({ pattern: '**/*.md', base: './src/content/posts' }),
  schema: z
    .object({
      title: z.string(),
      description: z.string(),
      pubDate: z.coerce.date().optional(),
      date: z.coerce.date().optional(),
      updatedDate: z.coerce.date().optional(),
      lang: z.enum(['en', 'es']).default('en'),
      tags: z.array(z.string()).default([]),
      draft: z.boolean().default(false),
      ogImage: z.string().optional(),
      repoUrl: z.string().url().optional(),
      translationSlug: z.string().optional(),
    })
    .refine((data) => Boolean(data.pubDate || data.date), {
      message: 'Post frontmatter requires either `pubDate` or `date`.',
    })
    .transform((data) => ({
      ...data,
      pubDate: (data.pubDate ?? data.date)!,
    })),
});

export const collections = { posts };
