import { useDisableDifferenceEmbeddingDataset } from '@/components/knowledge-base-item';
import { Button } from '@/components/ui/button';
import { Form } from '@/components/ui/form';
import { MultiSelect } from '@/components/ui/multi-select';
import { KnowledgeListKeys } from '@/hooks/use-knowledge-request';
import { useQuery } from '@tanstack/react-query';
import { useDebounce } from 'ahooks';
import { ArrowRight, BookOpen, Database, Eraser } from 'lucide-react';
import { useForm } from 'react-hook-form';

type ContextPickerProps = {
  memoryIds: string[];
  datasetIds: string[];
  onDatasetsChange: (ids: string[]) => void;
  onOpenMemory: () => void;
  onOpenKnowledge: () => void;
  onClear: () => void;
  onChoose: () => void;
};

function ContextFields({
  memoryIds,
  datasetIds,
  onDatasetsChange,
  onOpenMemory,
  onOpenKnowledge,
  onClear,
  onChoose,
}: ContextPickerProps) {
  const {
    datasetOptions,
    handleSearchChange,
    loading,
    searchString,
    handleScroll,
    hasNextPage,
  } = useDisableDifferenceEmbeddingDataset('dataset_ids');
  const debouncedSearch = useDebounce(searchString, { wait: 500 });
  // Observe the shared selector's queries without issuing separate requests.
  const { error: listError, refetch } = useQuery({
    queryKey: KnowledgeListKeys.list(false, debouncedSearch, 10),
    enabled: false,
  });
  const { error: selectionError, refetch: refetchSelection } = useQuery({
    queryKey: KnowledgeListKeys.byIds([...new Set(datasetIds)].sort()),
    enabled: false,
  });
  const error = listError || selectionError;
  const retry = () => {
    if (listError) void refetch();
    if (selectionError) void refetchSelection();
  };

  return (
    <div className="mx-auto h-full w-full max-w-3xl space-y-8 overflow-y-auto p-4 md:p-8 text-text-primary">
      <header className="space-y-2">
        <h1 className="text-xl font-semibold">Next chat context</h1>
        <p className="text-sm text-text-secondary">
          Selected pages and dataset results can reach the harness model.
          Knowledge searches may use your configured embedding provider.
        </p>
      </header>
      <section className="space-y-3 border-b border-border-button pb-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h2 className="flex items-center gap-2 text-sm font-medium">
            <BookOpen className="size-4" />
            Memory pages
          </h2>
          <Button variant="outline" onClick={onOpenMemory}>
            Select pages
          </Button>
        </div>
        <p className="text-sm text-text-secondary">
          {memoryIds.length === 0
            ? 'No pages selected'
            : `${memoryIds.length} selected`}
        </p>
      </section>
      <section className="min-w-0 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h2
            id="desktop-context-datasets"
            className="flex items-center gap-2 text-sm font-medium"
          >
            <Database className="size-4" />
            Knowledge bases
          </h2>
          <Button variant="outline" onClick={onOpenKnowledge}>
            Manage knowledge
          </Button>
        </div>
        <MultiSelect
          aria-labelledby="desktop-context-datasets"
          options={datasetOptions}
          onValueChange={onDatasetsChange}
          value={datasetIds}
          defaultValue={datasetIds}
          placeholder="Select knowledge bases"
          variant="inverted"
          maxCount={100}
          showSelectAll={false}
          searchValue={searchString}
          onSearchChange={handleSearchChange}
          isSearching={loading}
          shouldFilter={false}
          onListScroll={hasNextPage ? handleScroll : undefined}
        />
        {error && (
          <div role="alert" className="space-y-2 text-sm text-state-error">
            <p className="break-words">
              {error.message || 'Could not load knowledge bases.'}
            </p>
            <Button variant="outline" onClick={retry}>
              Retry
            </Button>
          </div>
        )}
      </section>
      <footer className="space-y-4 border-t border-border-button pt-6">
        <p className="text-sm text-text-secondary">
          Selections clear when a session starts. End that chat to withdraw
          access.
        </p>
        <div className="flex flex-wrap items-center justify-end gap-2">
          <Button
            variant="ghost"
            onClick={onClear}
            disabled={!memoryIds.length && !datasetIds.length}
          >
            <Eraser />
            Clear selection
          </Button>
          <Button onClick={onChoose}>
            Choose harness
            <ArrowRight />
          </Button>
        </div>
      </footer>
    </div>
  );
}

export default function ContextPicker(props: ContextPickerProps) {
  const form = useForm({
    values: { dataset_ids: props.datasetIds },
  });

  return (
    <Form {...form}>
      <ContextFields {...props} />
    </Form>
  );
}
