CREATE TABLE `captures` (
	`id` text PRIMARY KEY NOT NULL,
	`owner` text NOT NULL,
	`label` text NOT NULL,
	`category` text NOT NULL,
	`created` text NOT NULL,
	`width` integer NOT NULL,
	`height` integer NOT NULL,
	`descriptor` text NOT NULL,
	`feature_version` text NOT NULL,
	`original_key` text NOT NULL,
	`preview_key` text NOT NULL,
	`mime` text NOT NULL
);
--> statement-breakpoint
CREATE TABLE `layouts` (
	`owner` text PRIMARY KEY NOT NULL,
	`updated` text NOT NULL,
	`data` text NOT NULL
);
