import { integer, sqliteTable, text } from 'drizzle-orm/sqlite-core';
export const captures=sqliteTable('captures',{
 id:text('id').primaryKey(),owner:text('owner').notNull(),label:text('label').notNull(),category:text('category').notNull(),created:text('created').notNull(),
 width:integer('width').notNull(),height:integer('height').notNull(),descriptor:text('descriptor').notNull(),featureVersion:text('feature_version').notNull(),
 originalKey:text('original_key').notNull(),previewKey:text('preview_key').notNull(),mime:text('mime').notNull()
});
export const layouts=sqliteTable('layouts',{owner:text('owner').primaryKey(),updated:text('updated').notNull(),data:text('data').notNull()});
